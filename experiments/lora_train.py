"""Fit rank-eight Q/V adapters in the two final attention blocks of MegaDescriptor."""
import math
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from baseline.features import write_json
from experiments.lora_data import backbone, CACHE, CONFIG, OUT, SEED, frame
from experiments.graphs import OUT as EXPERIMENTS


class QVAdapter(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base=base
        self.rank=rank
        self.down=nn.Linear(base.in_features,2*rank,bias=False)
        self.up=nn.ModuleList(nn.Linear(rank,base.in_features,bias=False) for _ in range(2))
        for layer in self.up:
            nn.init.zeros_(layer.weight)
    def forward(self,x):
        q,k,v=self.base(x).chunk(3,dim=-1)
        dq,dv=self.down(x).chunk(2,dim=-1)
        return torch.cat((q+2*self.up[0](dq),k,v+2*self.up[1](dv)),dim=-1)


class Tail(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.blocks=net.layers[-1].blocks
        self.norm=net.norm
        self.head=net.head
        for block in self.blocks:
            block.attn.qkv=QVAdapter(block.attn.qkv)
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            vec=self.head(self.norm(self.blocks(x.bfloat16())))
        return F.normalize(vec.float())


def validation_ids(rows,kind):
    if kind=='lizard':
        return rows.index[rows.role.eq('instance_check')].to_numpy()
    ev=pd.read_csv(EXPERIMENTS/f'{kind}_image/holdout.csv').image_id
    candidates=rows[rows.role.eq('tuning') & ~rows.identity.isin(rows.loc[ev,'identity'])]
    if len(candidates)<=800:return candidates.index.to_numpy()
    # Deterministic identity-stratified cap to limit the dominance of long encounter sequences.
    rng=np.random.default_rng(SEED)
    parts=[rng.choice(g.index,min(len(g),12),replace=False) for _,g in candidates.groupby('identity')]
    return np.concatenate(parts)


def positions(index,selected):
    pos=index.get_indexer(selected)
    assert (pos>=0).all()
    return pos


def save_split(folder,rows,kind,fit_ids,val_ids,common_ids=None):
    split=rows[['role','orientation']].copy()
    split['used_for_fit']=rows.index.isin(fit_ids)
    split['used_for_selection']=rows.index.isin(val_ids)
    if kind=='lizard':
        split['used_for_synthetic_test']=rows.role.eq('instance_test')
    else:
        common=common_ids if common_ids is not None else pd.read_csv(EXPERIMENTS/f'{kind}_image/holdout.csv').image_id
        split['used_for_common_holdout']=rows.index.isin(common)
    split.to_csv(folder/'split.csv')


@torch.no_grad()
def encode(net,data,pos):
    net.eval()
    result=[]
    for where in np.array_split(pos,max(1,math.ceil(len(pos)/32))):
        x=torch.from_numpy(np.asarray(data[where])).cuda()
        result.append(net(x).cpu().numpy())
    return np.concatenate(result)


def pair_ap(emb,labels):
    a,b=np.triu_indices(len(labels),1)
    return float(average_precision_score(labels[a]==labels[b],(emb@emb.T)[a,b]))


def instance_score(a,b):
    # Mean reciprocal rank against all original images from the withheld source-photo set.
    s=b@a.T
    ranks=1+(s>np.diag(s)[:,None]).sum(axis=1)
    return float(np.mean(1/ranks))


def adapter_state(tail):
    return {k:p.detach().cpu().clone() for k,p in tail.named_parameters() if p.requires_grad}


def train(kind,*,rows=None,folder=None,cache=None,val_ids=None,common_ids=None):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    rng=np.random.default_rng(SEED)
    rows=frame(kind) if rows is None else rows
    folder=OUT/kind if folder is None else folder
    cache=CACHE/kind if cache is None else cache
    view_count=3 if kind=='lizard' else 2
    arrays=[np.load(cache/f'view{i}.npy',mmap_mode='r') for i in range(view_count)]
    indices=[pd.Index(np.load(cache/f'ids{i}.npy')) for i in range(view_count)]
    assert np.array_equal(rows.index,indices[0])
    fit_ids=rows.index[rows.role.eq('instance_fit' if kind=='lizard' else 'gallery')].to_numpy()
    if val_ids is None:
        val_ids=validation_ids(rows,kind)
    assert set(fit_ids).isdisjoint(val_ids)
    save_split(folder,rows,kind,fit_ids,val_ids,common_ids)
    fit=rows.loc[fit_ids]
    labels,classes=pd.factorize(fit_ids if kind=='lizard' else fit.identity,sort=True)
    by_label=[np.flatnonzero(labels==i) for i in range(len(classes))]
    views=fit.orientation.fillna('').to_numpy()
    fit_pos=[positions(idx,fit_ids) for idx in indices[:2]]
    val_pos=positions(indices[0],val_ids)
    truth=rows.loc[val_ids,'identity'].to_numpy()
    net=backbone()
    tail=Tail(net).cuda().eval()
    del net
    tail_params=[p for p in tail.parameters() if p.requires_grad]
    count=sum(p.numel() for p in tail_params)
    assert count==98304
    frozen=encode(tail,arrays[0],np.arange(len(rows)))
    val_labels=truth if kind!='lizard' else None
    if kind=='lizard':
        check=positions(indices[2],val_ids)
        instance_frozen=encode(tail,arrays[2],check)
        base_score=instance_score(frozen[val_pos],instance_frozen)
    else:
        base_score=pair_ap(frozen[val_pos],val_labels)
    fit0=frozen[fit_pos[0]]
    centers=torch.tensor(np.stack([fit0[g].mean(axis=0) for g in by_label]),device='cuda')
    prototypes=nn.Parameter(F.normalize(centers))
    optimizer=torch.optim.AdamW([{'params':tail_params,'lr':.0006},
                                 {'params':[prototypes],'lr':.001}],weight_decay=.01)
    best_score=-1.
    history=[]
    # 12 identities per batch; encourage different photographs and, when available, viewpoints.
    for epoch in range(1,7):
        loss_sum=0.
        steps=max(24,math.ceil(len(fit)/24))
        for step in range(steps):
            batch=[]
            for label in rng.choice(len(classes),12,replace=False):
                group=by_label[label]
                a=rng.choice(group)
                different=group[(group!=a)&(views[group]!=views[a])]
                others=group[group!=a]
                b=rng.choice(different) if len(different) else (rng.choice(others) if len(others) else a)
                batch.extend([a,b])
            batch=np.asarray(batch)
            flip=int(rng.integers(2))
            x=np.empty((len(batch),*arrays[0].shape[1:]),np.float16)
            for view in (0,1):
                subset=np.arange(len(batch))%2==(flip^view)
                x[subset]=arrays[view][fit_pos[view][batch[subset]]]
            feat=tail(torch.from_numpy(x).cuda())
            target=torch.as_tensor(labels[batch],device='cuda')
            sim=feat@F.normalize(prototypes).T
            onehot=F.one_hot(target,len(classes)).float()
            loss_arc=F.cross_entropy(25*(sim-.18*onehot),target)
            scores=(feat@feat.T)/.09
            scores=scores.masked_fill(torch.eye(len(batch),dtype=torch.bool,device='cuda'),-1e4)
            loss_pair=F.cross_entropy(scores,torch.arange(len(batch),device='cuda')^1)
            loss=.5*loss_pair+.5*loss_arc
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(tail_params+[prototypes],3.)
            optimizer.step()
            loss_sum+=loss.item()
        validation=encode(tail,arrays[0],val_pos)
        if kind=='lizard':
            score=instance_score(validation,encode(tail,arrays[2],check))
        else:
            score=pair_ap(validation,val_labels)
        history.append(dict(epoch=epoch,loss=loss_sum/steps,selection_score=score))
        print(kind,history[-1],flush=True)
        if score>best_score:
            best_epoch,best_score=epoch,score
            best=adapter_state(tail)
    tail.load_state_dict(best,strict=False)
    with torch.no_grad():
        final=encode(tail,arrays[0],np.arange(len(rows)))
    assert np.isfinite(final).all() and not np.allclose(final,frozen)
    torch.save(dict(model=CONFIG.model_id,revision=CONFIG.revision,rank=8,alpha=16,epoch=best_epoch,weights=best),folder/'adapter.pt')
    np.savez(folder/'vectors.npz',image_id=rows.index.to_numpy(),frozen=frozen,adapted=final)
    info=dict(species=kind,model=CONFIG.model_id,revision=CONFIG.revision,parameters=count,fit=len(fit_ids),
              train_classes=len(classes),selection=len(val_ids),selection_epoch=best_epoch,
              frozen_selection=base_score,adapted_selection=best_score,epochs=history)
    if kind=='lizard':
        test=rows.index[rows.role.eq('instance_test')].to_numpy()
        assert set(test).isdisjoint(fit_ids) and set(test).isdisjoint(val_ids)
        p0=positions(indices[0],test)
        p2=positions(indices[2],test)
        tail.load_state_dict(best,strict=False)
        adapted_test=encode(tail,arrays[2],p2)
        for block in tail.blocks:
            for up in block.attn.qkv.up:
                nn.init.zeros_(up.weight)
        frozen_test=encode(tail,arrays[2],p2)
        info['synthetic_test_photos']=len(test)
        for name,reference,queries in [('frozen',frozen[p0],frozen_test),('adapted',final[p0],adapted_test)]:
            sim=queries@reference.T
            info[name+'_test_mrr']=instance_score(reference,queries)
            info[name+'_test_top1']=float(np.mean(sim.argmax(axis=1)==np.arange(len(test))))
            margin=sim.diagonal().copy()
            np.fill_diagonal(sim,-np.inf)
            info[name+'_test_margin']=float(np.median(margin-sim.max(axis=1)))
        info['selection_metric']='MRR of synthetic transform on selection photos'
    write_json(folder/'training.json',info)
    print(kind,'TRAINED',flush=True)


if __name__=='__main__':
    for kind in sys.argv[1:] or ('lynx','salamander','lizard','turtle'):
        train(kind)
