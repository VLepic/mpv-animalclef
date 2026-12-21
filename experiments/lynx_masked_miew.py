"""Measure the body, its surrounding pixels and the same untreated MiewID crop."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset

from experiments.hsu_reproduction.data import load_image,square
from experiments.hsu_reproduction.features import Miew,normalize
from experiments.graphs import EMB,META,OUT,ROOT
from experiments.lynx_registered_fur import parents

DEST = OUT/'135_lynx_masked_miew'
SEED = 135


def tensor(image):
    return torch.from_numpy(np.array(square(image,512))).permute(2,0,1)


class Crops(Dataset):
    def __init__(self,rows,folder=None):
        self.rows = rows
        self.folder = folder if folder is not None else Path(json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root'])
        self.items = {int(r['image_id']):r for r in json.loads((self.folder/'records.json').read_text())}
        self.valid = rows.index.to_series().map(lambda i:self.items[i]['status']=='sam_mask')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,k):
        row = self.rows.iloc[k]
        rec = self.items[row.name]
        source = load_image(row.path)
        assert source.size==(rec['width'],rec['height'])
        box = rec['crop_box']
        crop = source.crop(box)
        with Image.open(self.folder/rec['mask_path']) as img:
            mask = img.convert('L').crop(box).point(lambda p:255 if p else 0)
        neutral = Image.new('RGB',crop.size,(127,127,127))
        body = Image.composite(crop,neutral,mask)
        scene = Image.composite(neutral,crop,mask)
        return torch.stack([tensor(v) for v in (crop,body,scene)])


class Head(nn.Module):
    def __init__(self,model):
        super().__init__()
        b = model.backbone
        self.conv = b.conv_head
        self.post = nn.Sequential(b.bn2,b.global_pool,model.bn)
        self.down = nn.Conv2d(self.conv.in_channels,8,1,bias=False)
        self.up = nn.Conv2d(8,self.conv.out_channels,1,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y = self.post(self.conv(x)+2*self.up(self.down(x)))
        return F.normalize(y.float())


@torch.inference_mode()
def extract(model,head,rows,folder=None):
    data = Crops(rows,folder)
    b = model.backbone
    prefix = nn.Sequential(b.conv_stem,b.bn1,b.blocks)
    names = ('crop','body','scene')
    banks = {k:[] for k in names}
    cached = []
    loader = DataLoader(data,batch_size=6,num_workers=4,pin_memory=True)
    for batch in loader:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x = normalize(batch.flatten(0,1))
            pre = prefix(x)
            v = head(pre).reshape(len(batch),3,-1)
            if not cached:
                assert torch.cosine_similarity(v[:,0],F.normalize(model(x[::3]).float())).min()>.999
            cached.append(pre[1::3].cpu().float().numpy().astype('float16'))
        for i,k in enumerate(names):
            banks[k].append(v[:,i].cpu().numpy())
    return np.concatenate(cached),{k:np.concatenate(v) for k,v in banks.items()},data.valid


def train(head,pre,bank,rows,valid):
    fit = parents()['train']
    loc = rows.index.get_indexer(fit.index)
    assert (loc>=0).all()
    loc = loc[valid.to_numpy()[loc]]
    valid_fit = rows.iloc[loc]
    identities,classes = pd.factorize(valid_fit.identity,sort=True)
    groups = [np.flatnonzero(identities==i) for i in range(len(classes))]
    repeated = [i for i,g in enumerate(groups) if len(g)>=2]
    sides = valid_fit.orientation.fillna('').to_numpy()
    centers = np.stack([bank[loc[g]].mean(0) for g in groups])
    prototypes = nn.Parameter(F.normalize(torch.tensor(centers,device='cuda')))
    params = [p for p in head.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==8*(328+2152)
    optimizer = torch.optim.AdamW([{'params':params,'lr':.0005},{'params':[prototypes],'lr':.001}],weight_decay=.01)
    x = torch.tensor(pre[loc],device='cuda',dtype=torch.bfloat16)
    rng = np.random.default_rng(SEED)
    losses,samples = [],[]
    for step in range(96):
        batch = []
        for i in rng.permutation(repeated):
            g = groups[i]
            a = rng.choice(g)
            other = g[(g!=a)&(sides[g]!=sides[a])]
            b = rng.choice(other if len(other) and rng.random()<.5 else g[g!=a])
            batch.extend([a,b])
        batch = np.array(batch)
        samples.append(valid_fit.index.to_numpy()[batch])
        v = head(x[batch])
        y = torch.tensor(identities[batch],device='cuda')
        scores = v@F.normalize(prototypes).T
        cls = F.cross_entropy(25*(scores-.18*F.one_hot(y,len(classes))),y)
        target = torch.arange(len(batch),device='cuda')^1
        pair = F.cross_entropy((v@v.T/.09).fill_diagonal_(-1e4),target)
        loss = .5*(cls+pair)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params+[prototypes],3)
        optimizer.step()
        losses.append(float(loss.detach()))
    pd.DataFrame(samples).to_csv(DEST/'training_batches.csv',index=False)
    valid_fit[['identity','orientation']].to_csv(DEST/'training_photos.csv')
    pd.DataFrame({'step':np.arange(1,97),'loss':losses}).to_csv(DEST/'training.csv',index=False)
    return {n:p.detach().cpu() for n,p in head.named_parameters() if p.requires_grad}


def main():
    torch.manual_seed(SEED)
    rows = META[META.dataset.eq('LynxID2025')]
    weights = EMB.parent/'weights/LynxID2025.pt'
    model = Miew().cuda().eval().requires_grad_(False)
    loaded = model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=False)
    assert not loaded.unexpected_keys
    head = Head(model).cuda().eval()
    with np.load(OUT/'62_reference_gallery/lynx/miew.npz') as prev:
        ix = pd.Index(prev['image_id']).get_indexer(rows.index)
        assert (ix>=0).all()
        archive = prev['vectors'][ix]
    loc = np.sort(np.random.default_rng(SEED).choice(len(rows),64,replace=False))
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        scores = []
        for chunk in np.array_split(loc,8):
            x = torch.stack([tensor(load_image(path)) for path in rows.path.iloc[chunk]])
            new = F.normalize(model(normalize(x)).float()).cpu().numpy()
            scores.extend(np.einsum('ij,ij->i',new,archive[chunk]))
    assert min(scores)>.998
    pd.DataFrame({'image_id':rows.index[loc],'cosine':scores}).to_csv(DEST/'reproduction.csv',index=False)
    pre,bank,valid = extract(model,head,rows)
    print('read',len(rows),'valid',int(valid.sum()),flush=True)
    state = train(head,pre,bank['body'],rows,valid)
    torch.save(dict(rank=8,alpha=16,base_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),weights=state),DEST/'adapter.pt')
    with torch.inference_mode():
        adapted = np.concatenate([head(torch.tensor(v,device='cuda',dtype=torch.bfloat16)).cpu().numpy()
                                  for v in np.array_split(pre,(len(rows)+23)//24)])
    assert np.isfinite(adapted).all()
    np.savez(DEST/'vectors.npz',ids=rows.index.to_numpy(),valid=valid.to_numpy(),whole=archive,
             **bank,adapted=adapted)
    print('encoded',len(rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
