"""Refine turtle head LoRA with supervised left-to-right retrieval on historical animals."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments import lora_data, lora_train
from experiments.graphs import META, OUT
from experiments.turtle_historical_head_lora import DEST as HIST

DEST = OUT/'168_turtle_cross_side_heads'
SIDES = {'left':'left','topleft':'left','right':'right','topright':'right','top':'other','down':'other','front':'other'}


def main():
    torch.set_num_threads(3)
    torch.manual_seed(168)
    rows = pd.read_csv(HIST/'photo_roles.csv').set_index('image_id')
    rows = rows[rows.valid].copy()
    rows['crop'] = [lora_data.ROOT/p for p in rows.path]
    rows['side'] = rows.orientation.map(SIDES)
    rows['date'] = META.date.loc[rows.index]
    cache = Path('/tmp/animalclef123-turtle-head-prefix')
    net = lora_data.backbone()
    if not (cache/'ids0.npy').exists() or not (cache/'view0.npy').exists():
        lora_data.prepare('turtle',net,rows=rows,target=DEST,folder=cache)
    ids = pd.Index(np.load(cache/'ids0.npy'))
    assert ids.equals(rows.index)
    prefix = np.load(cache/'view0.npy',mmap_mode='r')
    state = torch.load(HIST/'adapter.pt',weights_only=True,map_location='cpu')
    tail = lora_train.Tail(net).cuda().eval()
    params = {name:p for name,p in tail.named_parameters() if p.requires_grad}
    assert set(params)==set(state['weights']) and sum(p.numel() for p in params.values())==98304
    tail.load_state_dict(state['weights'],strict=False)
    with np.load(HIST/'vectors.npz') as data:
        assert np.array_equal(data['image_id'],ids)
        parent = data['adapted']
    rng = np.random.default_rng(168)
    sample = np.sort(rng.choice(len(ids),64,replace=False))
    expected = F.normalize(torch.tensor(parent[sample]).float()).numpy()
    restored = lora_train.encode(tail,prefix,sample)
    check=(expected*restored).sum(1)
    assert check.min()>.999
    pd.DataFrame({'image_id':ids[sample],'cosine':check}).to_csv(DEST/'reproduction.csv',index=False)
    fit = rows[rows.role.eq('gallery') & rows.side.isin(['left','right'])]
    groups = {(who,side):ids.get_indexer(g.index) for (who,side),g in fit.groupby(['identity','side'])}
    names = sorted({who for who,side in groups if (who,'left') in groups and (who,'right') in groups})
    dates = rows.date.to_numpy()
    opt = torch.optim.AdamW(params.values(),lr=.00008,weight_decay=.01)
    sampled, losses = [],[]
    for step in range(96):
        batch=[]
        for animal in rng.choice(names,16,replace=False):
            l=rng.choice(groups[animal,'left'])
            right=groups[animal,'right']
            different=right[dates[right]!=dates[l]]
            r=rng.choice(different if len(different) else right)
            batch.extend([l,r])
        sampled.append(ids[batch].to_numpy())
        x=torch.from_numpy(prefix[batch]).cuda()
        v=tail(x)
        original=F.normalize(torch.from_numpy(parent[batch].astype('float32')).cuda())
        score=(v[::2]@v[1::2].T)/.075
        target=torch.arange(16,device='cuda')
        loss_pair=(F.cross_entropy(score,target)+F.cross_entropy(score.T,target))/2
        drift=(1-(v*original).sum(dim=1)).mean()
        loss=loss_pair+.4*drift
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),2.)
        opt.step()
        losses.append(dict(step=step+1,loss=loss.item(),pair=loss_pair.item(),drift=drift.item()))
    adapted=lora_train.encode(tail,prefix,np.arange(len(ids)))
    assert np.isfinite(adapted).all() and np.isin(sampled,fit.index).all()
    np.savez(DEST/'vectors.npz',image_id=ids.to_numpy(),cross=adapted.astype(np.float32))
    torch.save(dict(rank=8,alpha=16,base_sha256=hashlib.sha256((HIST/'adapter.pt').read_bytes()).hexdigest(),
                    weights={k:v.detach().cpu() for k,v in params.items()}),DEST/'adapter.pt')
    pd.DataFrame(sampled).to_csv(DEST/'training_batches.csv',index=False)
    pd.DataFrame(losses).to_csv(DEST/'training.csv',index=False)
    print('eligible',len(names),'animals, used',len(np.unique(sampled)),'photos; encoded',len(ids),flush=True)


if __name__=='__main__':
    main()
