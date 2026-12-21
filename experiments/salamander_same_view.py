"""Fit masked MiewID LoRA adapters to recurring salamanders within each view."""
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.hsu_reproduction.features import Miew,normalize
from experiments.graphs import EMB,META,OUT,ROOT
from experiments.lynx_masked_miew import Crops,Head
from experiments.salamander_masked_miew import DEST as BODY,SEG

DEST = OUT/'140_salamander_same_view'


def splits():
    split = pd.read_csv(BODY/'folds.csv').set_index('image_id')
    old = pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv').set_index('image_id')
    out = {}
    for fold,held in [('new0','new1'),('new1','new0')]:
        out[fold] = {part:split.index[(split.panel==fold)&(split.part==part)] for part in ('fit','cal')}
        out[fold]['eval'] = split[split.panel.eq(held)].index
    out['original'] = {k:old.index[old.role.eq(k)] for k in ('fit','cal','eval')}
    for v in out.values():
        idx = [set(META.identity.loc[a]) for a in v.values()]
        assert idx[0].isdisjoint(idx[1]|idx[2]) and idx[1].isdisjoint(idx[2])
    return out


@torch.inference_mode()
def prefix(model,rows,expected):
    b = model.backbone
    data = Crops(rows,SEG)
    assert data.valid.all()
    loader = DataLoader(data,batch_size=16,num_workers=4,pin_memory=True)
    arrays,checks = [],[]
    head = Head(model).cuda().eval()
    for batch in loader:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p = b.blocks(b.bn1(b.conv_stem(normalize(batch[:,1]))))
        arrays.append(p.to(torch.float16).cpu().numpy())
        checks.append(head(p).cpu().numpy())
    checks = np.einsum('ij,ij->i',expected,np.concatenate(checks))
    assert checks.min()>.998
    pd.DataFrame({'image_id':rows.index,'cosine':checks}).to_csv(DEST/'reproduction.csv',index=False)
    return np.concatenate(arrays)


def train(model,rows,ids,pre,body,fold,weight_hash):
    torch.manual_seed(140)
    rng = np.random.default_rng(140)
    head = Head(model).cuda().eval()
    hard = {}
    dates = rows.date.to_numpy()
    for view in ('top','right'):
        subset = rows.loc[ids]
        groups = [rows.index.get_indexer(g.index) for _,g in subset[subset.orientation.eq(view)].groupby('identity') if len(g)>=2]
        desc = np.stack([body[g].mean(axis=0) for g in groups])
        desc /= np.linalg.norm(desc,axis=1,keepdims=True)
        hard[view] = groups,desc@desc.T
    weights = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights,lr=.0005,weight_decay=.01)
    batches,losses = [],[]
    for step in range(96):
        view = 'top' if step%2==0 else 'right'
        groups,s = hard[view]
        anchors = rng.choice(len(groups),8,replace=False)
        selected = list(anchors)
        for i in anchors:
            others = np.setdiff1d(np.arange(len(groups)),selected)
            selected.append(rng.choice(others[np.argsort(-s[i,others])[:5]]))
        batch = []
        for i in selected:
            g = groups[i]
            a = rng.choice(g)
            other = g[(g!=a)&pd.notna(dates[g])&(dates[g]!=dates[a])]
            b = rng.choice(other if len(other) and pd.notna(dates[a]) else g[g!=a])
            batch.extend([a,b])
        v = head(torch.tensor(pre[batch],device='cuda',dtype=torch.bfloat16))
        logits = ((v@v.T)/.075).fill_diagonal_(-1e4)
        loss = F.cross_entropy(logits,torch.arange(len(batch),device='cuda')^1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights,3)
        opt.step()
        batches.append(rows.index.to_numpy()[batch])
        losses.append(float(loss.detach()))
    pd.DataFrame(batches).to_csv(DEST/f'{fold}_batches.csv',index=False)
    pd.DataFrame({'step':np.arange(1,97),'loss':losses}).to_csv(DEST/f'{fold}_training.csv',index=False)
    state = {k:v.detach().cpu() for k,v in head.named_parameters() if v.requires_grad}
    torch.save(dict(rank=8,alpha=16,base_sha256=weight_hash,weights=state),DEST/f'{fold}_adapter.pt')
    with torch.inference_mode():
        return np.concatenate([head(torch.tensor(b,device='cuda',dtype=torch.bfloat16)).cpu().numpy() for b in np.array_split(pre,88)])


def main():
    rows = META[META.dataset.eq('SalamanderID2025')]
    weights = EMB.parent/'weights/SalamanderID2025.pt'
    checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = Miew().cuda().eval().requires_grad_(False)
    loaded = model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=False)
    assert not loaded.unexpected_keys
    with np.load(BODY/'vectors.npz') as data:
        assert np.array_equal(rows.index,data['ids'])
        raw = data['body']
    pre = prefix(model,rows,raw)
    bank = {}
    for fold,s in splits().items():
        bank[fold] = train(model,rows,s['fit'],pre,raw,fold,checksum)
        print(fold,flush=True)
    np.savez(DEST/'adapted.npz',ids=rows.index.to_numpy(),**bank)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
