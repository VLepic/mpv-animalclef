"""Train two matched adapters on disjoint lynx identities, only one with a spatial loss."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.graphs import META, OUT
from experiments.lora_data import backbone, CACHE, CONFIG
from experiments.lora_train import Tail, adapter_state
from experiments.lynx_regional_embeddings import DEST as REGIONS, encode, pool
from experiments.lynx_regional_eval import bank, evaluate
from experiments.lynx_registered_fur import parents

DEST = OUT/'134_lynx_spatial_lora'
SEED = 134


def sample(fit):
    labels,names = pd.factorize(fit.identity,sort=True)
    by_id = [np.flatnonzero(labels==i) for i in range(len(names))]
    side = fit.orientation.fillna('').map({'left':0,'right':1}).fillna(-1).to_numpy(int)
    available = [[group[side[group]==k] for k in (0,1)] for group in by_id]
    rng = np.random.default_rng(SEED)
    eligible = [i for i,parts in enumerate(available) if max(map(len,parts))>=2]
    repeated = [i for i,g in enumerate(by_id) if len(g)>=2]
    n_same = min(len(eligible), round(2*len(repeated)/3))
    batches = []
    for _ in range(96):
        same = rng.choice(eligible,n_same,replace=False)
        others = rng.permutation(np.setdiff1d(repeated,same))
        batch = []
        for i in same:
            choices = [p for p in available[i] if len(p)>=2]
            group = choices[rng.integers(len(choices))]
            batch.extend(rng.choice(group,2,replace=False))
        for i in others:
            g = by_id[i]
            if len(g)<2:
                raise ValueError('Each sampled lynx needs two different training photos')
            a = rng.choice(g)
            other = g[(side[g]>=0)&(side[g]!=side[a])]
            b = rng.choice(other if len(other) else g[g!=a])
            batch.extend([a,b])
        batches.append(batch)
    return labels,side,np.array(batches)


def spatial_loss(parts,residual,mass,side):
    weights = torch.minimum(mass[:,None],mass[None,:])
    weights = weights*(weights>=2)
    eligible = (weights.gt(0).sum(-1)>=3) & side[:,None].eq(side) & side[:,None].ge(0)
    eligible.fill_diagonal_(False)
    target = torch.arange(len(side),device=side.device)^1
    keep = eligible.gather(1,target[:,None]).flatten() & (eligible.sum(1)>=2)
    sim = sum(torch.einsum('ipd,jpd->ijp',v,v) for v in (parts,residual))*.5
    score = (sim*weights).sum(-1)/weights.sum(-1).clamp_min(.01)
    if not keep.any():
        return score.sum()*0
    return F.cross_entropy((score/.10).masked_fill(~eligible,-1e4)[keep],target[keep])


def train(name,fit,frozen,prefix,area,ids,batches,labels,sides):
    torch.manual_seed(SEED)
    model = Tail(backbone()).cuda().eval()
    pos = ids.get_indexer(fit.index)
    assert (pos>=0).all()
    cache = torch.tensor(np.asarray(prefix[pos]),device='cuda')
    mask = torch.tensor(area[pos],device='cuda')
    y = torch.tensor(labels,device='cuda')
    side = torch.tensor(sides,device='cuda')
    n = len(set(labels))
    centers = np.stack([frozen['full'][pos[labels==i]].astype('f').mean(axis=0) for i in range(n)])
    protos = torch.nn.Parameter(F.normalize(torch.tensor(centers,device='cuda')))
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==98304
    opt = torch.optim.AdamW([{'params':params,'lr':.0006},{'params':[protos],'lr':.001}],weight_decay=.01)
    history = []
    for step,indices in enumerate(batches,start=1):
        batch = torch.tensor(indices,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens = model.norm(model.blocks(cache[batch].bfloat16())).float()
        full,_,parts,residual,mass = pool(tokens,mask[batch])
        target = y[batch]
        s = full @ F.normalize(protos).T
        cls = F.cross_entropy(25*(s-.18*F.one_hot(target,n)),target)
        self_mask = torch.eye(len(batch),device='cuda',dtype=torch.bool)
        pair = F.cross_entropy(((full@full.T)/.09).masked_fill(self_mask,-1e4),torch.arange(len(batch),device='cuda')^1)
        local = spatial_loss(parts,residual,mass,side[batch])
        loss = .5*(cls+pair)
        if name=='spatial':
            loss = loss+.5*local
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params+[protos],3.)
        opt.step()
        history.append(dict(step=step,epoch=1+(step-1)//24,classification=float(cls.detach()),pair=float(pair.detach()),local=float(local.detach())))
        if step%24==0:
            print(name,step,flush=True)
    pd.DataFrame(history).to_csv(DEST/f'{name}_training.csv',index=False)
    torch.save(dict(model=CONFIG.model_id,revision=CONFIG.revision,rank=8,alpha=16,epoch=4,weights=adapter_state(model)),DEST/f'{name}_adapter.pt')
    del opt,cache,mask
    full,body,region,residual,mass = encode(model,prefix,area)
    np.savez(DEST/f'{name}.npz',ids=ids.to_numpy(),full=full,body=body,region=region,residual=residual,mass=mass)


def main():
    frozen = bank(REGIONS/'frozen.npz')
    ids = pd.Index(frozen['ids'])
    with np.load(REGIONS/'mask_coverage.npz') as mask:
        assert np.array_equal(ids,mask['ids'])
        area = mask['coverage']
    fold = CACHE/'lynx'
    assert np.array_equal(ids,np.load(fold/'ids0.npy'))
    prefix = np.load(fold/'view0.npy',mmap_mode='r')
    cases = parents()
    fit = META.loc[cases['train'].index,['identity','orientation']]
    dev = set(fit.identity)
    assert dev.isdisjoint(META.identity.loc[cases['cal'].index]) and dev.isdisjoint(META.identity.loc[cases['mixed'].index])
    labels,sides,batches = sample(fit)
    pd.DataFrame(fit.index.to_numpy()[batches]).to_csv(DEST/'training_batches.csv',index=False)
    fit.to_csv(DEST/'training_photos.csv')
    for name in ('control','spatial'):
        train(name,fit,frozen,prefix,area,ids,batches,labels,sides)
    models = {'frozen':frozen, **{n:bank(DEST/f'{n}.npz') for n in ('control','spatial')}}
    m = bank(OUT/'62_reference_gallery/lynx/miew.npz')
    ix = pd.Index(m['image_id']).get_indexer(ids)
    assert (ix>=0).all()
    basefile = OUT/'84_lynx_full_panel/rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
    evaluate(models,ids,m['vectors'][ix],DEST,'spatial',dev,basefile,matched_control='control_regional')


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
