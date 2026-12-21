"""Pool the same spatial cells of the frozen and adapted Swin on genuine SAM masks."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.graphs import OUT,ROOT
from experiments.lora_data import backbone,CACHE,CONFIG,frame,prepare
from experiments.lora_train import Tail

DEST = OUT/'133_lynx_regional_embeddings'
ORIGINAL = OUT/'60_species_lora/lynx'


def masks(ids):
    folder = Path(json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root'])
    records = {int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    areas = np.zeros((len(ids),12,12),'f')
    for k,i in enumerate(ids):
        r = records[i]
        if r['status']!='sam_mask':
            continue
        x,y,b,t = r['crop_box']
        mask = cv2.imread(str(folder/r['mask_path']),0)[y:t,x:b]
        areas[k] = cv2.resize(mask.astype('f')/255,(12,12),interpolation=cv2.INTER_AREA)
    return areas


def pool(tokens,area):
    global_vector = F.normalize(tokens.mean((1,2)))
    w = area * (area>=.5)
    body = (tokens*w[:,:,:,None]).sum((1,2))/w.sum((1,2))[:,None].clamp_min(.01)
    blocks = tokens.reshape(len(w),2,6,3,4,-1)
    weights = w.reshape(len(w),2,6,3,4)
    mass = weights.sum((2,4)).flatten(1,2)
    raw = (blocks*weights[:,:,:,:,:,None]).sum((2,4)).flatten(1,2)/mass[:,:,None].clamp_min(.01)
    return global_vector,F.normalize(body),F.normalize(raw,dim=-1),F.normalize(raw-body[:,None,:],dim=-1),mass


@torch.inference_mode()
def encode(tail,array,area):
    parts = [[] for _ in range(5)]
    for s in range(0,len(area),24):
        prefix = torch.tensor(array[s:s+24],device='cuda')
        weights = torch.as_tensor(area[s:s+24],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens = tail.norm(tail.blocks(prefix.bfloat16())).float()
        values = pool(tokens,weights)
        for part,x in zip(parts,values,strict=True):
            part.append(x.cpu().numpy().astype('float16'))
    return tuple(np.concatenate(v) for v in parts)


def main():
    rows = frame('lynx')
    folder = CACHE/'lynx'
    if not (folder/'view0.npy').exists() or not (folder/'ids0.npy').exists():
        model = backbone()
        prepare('lynx',model)
        del model
    prefix = np.load(folder/'view0.npy',mmap_mode='r')
    ids = pd.Index(np.load(folder/'ids0.npy'),name='image_id')
    assert ids.equals(rows.index) and prefix.shape==(len(ids),12,12,1536)
    area = masks(ids)
    np.savez_compressed(DEST/'mask_coverage.npz',ids=ids.to_numpy(),coverage=area)
    tail = Tail(backbone()).cuda().eval()
    checks = []
    with np.load(ORIGINAL/'vectors.npz') as prev:
        assert np.array_equal(prev['image_id'],ids)
        for name in ('frozen','adapted'):
            if name=='adapted':
                old = torch.load(ORIGINAL/'adapter.pt',weights_only=True,map_location='cpu')
                assert old['revision']==CONFIG.revision
                assert set(old['weights'])=={n for n,p in tail.named_parameters() if p.requires_grad}
                tail.load_state_dict(old['weights'],strict=False)
            vec,body,region,residual,mass = encode(tail,prefix,area)
            archived = prev[name]
            expected = vec.astype('f')
            check = np.einsum('ij,ij->i',archived,expected)/(np.linalg.norm(archived,axis=1)*np.linalg.norm(expected,axis=1))
            assert np.isfinite(check).all() and check.min()>.999
            checks.append(dict(model=name,photos=len(ids),min_cosine=check.min(),median_cosine=np.median(check)))
            np.savez(DEST/f'{name}.npz',ids=ids.to_numpy(),full=vec,body=body,region=region,residual=residual,mass=mass)
            print(name,len(ids),check.min(),flush=True)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main()
