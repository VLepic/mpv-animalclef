"""Cross-fit MiewID body adapters for top-to-right salamander recognition."""
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.hsu_reproduction.data import load_image
from experiments.hsu_reproduction.features import Miew,normalize
from experiments.graphs import EMB,META,OUT,ROOT
from experiments.lynx_masked_miew import Head,extract,tensor

DEST = OUT/'138_salamander_masked_miew'
TRANSFER = OUT/'109_salamander_density_transfer'
SEG = ROOT/'outputs/salamander_ablation/processed/c2f9213b56caba0e'
SEED = 138


def folds():
    source = pd.read_csv(TRANSFER/'panels.csv').set_index('image_id')
    a,b = [set(source[source.panel.eq(r)].identity) for r in ('new0','new1')]
    assert a.isdisjoint(b) and source.index.is_unique
    rng = np.random.default_rng(SEED)
    parts = []
    for name,p in source.groupby('panel'):
        # Stratify the identities that can supply cross-view positive pairs.
        mixed = p.groupby('identity').orientation.apply(lambda ys:{'top','right'}.issubset(set(ys)))
        train = set()
        for value in (False,True):
            names = rng.permutation(mixed[mixed==value].index)
            train.update(names[:round(2*len(names)/3)])
        parts.append(p.assign(part=np.where(p.identity.isin(train),'fit','cal')))
    return pd.concat(parts)


def train(model,rows,pre,body,split,fold,weights_hash):
    torch.manual_seed(SEED)
    head = Head(model).cuda().eval()
    fit = split[split.panel.eq(fold)&split.part.eq('fit')]
    pos = rows.index.get_indexer(fit.index)
    assert (pos>=0).all()
    groups = []
    for _,g in fit.groupby('identity'):
        t,r = [rows.index.get_indexer(g.index[g.orientation==view]) for view in ('top','right')]
        if len(t) and len(r):
            groups.append((t,r))
    dev_t = np.concatenate([g[0] for g in groups])
    dev_r = np.concatenate([g[1] for g in groups])
    easy = body[dev_t]@body[dev_r].T
    # Half of each batch consists of distinct confusing individuals in the frozen space.
    names_t,names_r = rows.identity.iloc[dev_t].to_numpy(),rows.identity.iloc[dev_r].to_numpy()
    names = pd.Index(np.unique(names_t))
    assert len(names)==len(groups) and list(names)==[rows.identity.iloc[t[0]] for t,_ in groups]
    neg = np.full((len(names),len(names)),-np.inf)
    for i,one in enumerate(names):
        for j,two in enumerate(names):
            if i!=j:
                neg[i,j] = easy[names_t==one][:,names_r==two].max()
    params = [p for p in head.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==19840
    optimizer = torch.optim.AdamW(params,lr=.0005,weight_decay=.01)
    rng = np.random.default_rng(SEED)
    samples,history = [],[]
    for step in range(96):
        anchors = rng.choice(len(groups),8,replace=False)
        chosen = list(anchors)
        for anchor in anchors:
            choices = np.setdiff1d(np.arange(len(groups)),chosen)
            hard = choices[np.argsort(-neg[anchor,choices])[:5]]
            chosen.append(rng.choice(hard))
        left = [rng.choice(groups[i][0]) for i in chosen]
        right = [rng.choice(groups[i][1]) for i in chosen]
        idx = np.r_[left,right]
        x = torch.tensor(pre[idx],device='cuda',dtype=torch.bfloat16)
        feat = head(x)
        t,r = feat.chunk(2)
        logits = t@r.T/.075
        truth = torch.arange(len(t),device='cuda')
        loss = .5*(F.cross_entropy(logits,truth)+F.cross_entropy(logits.T,truth))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,3)
        optimizer.step()
        history.append(float(loss.detach()))
        samples.append(rows.index.to_numpy()[idx])
    pd.DataFrame(samples).to_csv(DEST/f'{fold}_batches.csv',index=False)
    pd.DataFrame({'step':np.arange(1,97),'loss':history}).to_csv(DEST/f'{fold}_training.csv',index=False)
    state = {n:p.detach().cpu() for n,p in head.named_parameters() if p.requires_grad}
    torch.save(dict(rank=8,alpha=16,base_sha256=weights_hash,weights=state),DEST/f'{fold}_adapter.pt')
    with torch.inference_mode():
        return np.concatenate([head(torch.tensor(v,device='cuda',dtype=torch.bfloat16)).cpu().numpy()
                               for v in np.array_split(pre,(len(rows)+23)//24)])


def main():
    rows = META[META.dataset.eq('SalamanderID2025')]
    weights = EMB.parent/'weights/SalamanderID2025.pt'
    checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = Miew().cuda().eval().requires_grad_(False)
    loaded = model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=False)
    assert not loaded.unexpected_keys
    with np.load(OUT/'62_reference_gallery/salamander/miew.npz') as prev:
        ix = pd.Index(prev['image_id']).get_indexer(rows.index)
        assert (ix>=0).all()
        archive = prev['vectors'][ix]
    loc = np.sort(np.random.default_rng(SEED).choice(len(rows),64,replace=False))
    scores = []
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for chunk in np.array_split(loc,8):
            x = torch.stack([tensor(load_image(path)) for path in rows.path.iloc[chunk]])
            new = F.normalize(model(normalize(x)).float()).cpu().numpy()
            scores.extend(np.einsum('ij,ij->i',new,archive[chunk]))
    assert min(scores)>.998
    pd.DataFrame({'image_id':rows.index[loc],'cosine':scores}).to_csv(DEST/'reproduction.csv',index=False)
    pre,bank,valid = extract(model,Head(model).cuda().eval(),rows,SEG)
    assert valid.all()
    split = folds()
    split.to_csv(DEST/'folds.csv')
    for fold in ('new0','new1'):
        bank['adapted_'+fold] = train(model,rows,pre,bank['body'],split,fold,checksum)
        print(fold,'trained',flush=True)
    np.savez(DEST/'vectors.npz',ids=rows.index.to_numpy(),whole=archive,**bank)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
