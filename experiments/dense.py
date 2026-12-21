"""Frozen DINOv3 foreground, part and patch descriptors on the project split."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from experiments import graphs
from experiments.fusion import OUT, OLD

MODEL = 'timm/vit_large_patch16_dinov3.lvd1689m'
REV = '30c1109559f65dea34316b0d4842d35c5771fe11'
CACHE = OUT / '57_dinov3'
SIZE = 384

def resized(im):
    h,w = im.shape[:2]
    scale = SIZE/max(h,w)
    x = cv2.resize(im,(max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
    h,w = x.shape[:2]
    out = np.zeros((SIZE,SIZE,3),np.uint8)
    y0,x0 = (SIZE-h)//2,(SIZE-w)//2
    out[y0:y0+h,x0:x0+w] = x[:,:,::-1]
    return out


class Frames(Dataset):
    def __init__(self, kind, ids):
        self.kind,self.ids = kind,ids
        if kind == 'salamander':
            self.crop = json.loads((OLD/'salamander_heads/crops.json').read_text())
            self.seg = Path(json.loads((OLD/'salamander_ablation/segmentation_manifest.json').read_text())['root'])
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,i):
        image_id = self.ids[i]
        if self.kind=='salamander':
            im=cv2.imread(str(self.seg/'rgb'/f'{image_id}.png'))
            x,y,r,b=self.crop[str(image_id)]['box_in_body']
            part=im[y:b,x:r]
            if not part.size:
                part=im
        else:
            im=cv2.imread(str(Path('/data/animal-clef-26-zcu-fav')/graphs.META.loc[image_id,'path']))
            if im is None:
                raise IOError(image_id)
            ys,xs=np.where(im.max(axis=2)>28)
            if len(xs):
                im=im[ys.min():ys.max()+1,xs.min():xs.max()+1]
            part=np.ascontiguousarray(im[:,::-1])
        return np.stack([resized(im),resized(part)])


@torch.inference_mode()
def extract():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    weights=hf_hub_download(MODEL,'model.safetensors',revision=REV,cache_dir=OUT/'model_cache')
    net=timm.create_model('vit_large_patch16_dinov3',pretrained=False,num_classes=0,img_size=SIZE)
    net.load_state_dict(load_file(weights))
    net.cuda().eval()
    proj=torch.randn(1024,128,generator=torch.Generator().manual_seed(57)).cuda()/128**.5
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    CACHE.mkdir(exist_ok=True)
    for kind in ('lynx','salamander'):
        path=CACHE/f'{kind}_descriptors.npz'
        if path.exists(): continue
        ev,cal,gal,_=graphs.read(kind)
        ids=np.unique(np.r_[ev,cal,gal])
        loader=DataLoader(Frames(kind,ids),batch_size=8,num_workers=6,pin_memory=True)
        result={k:[] for k in ('cls','mean','patch','mask')}
        for step,frames in enumerate(loader):
            raw=frames.flatten(0,1).permute(0,3,1,2).cuda(non_blocking=True).float()/255
            valid=F.avg_pool2d((raw.amax(1,keepdim=True)>.09).float(),16,16)>.28
            with torch.autocast('cuda',dtype=torch.bfloat16):
                feats=net.forward_features((raw-mean)/std)
            tokens=feats[:,net.num_prefix_tokens:].float()
            fore=valid.flatten(2).transpose(1,2)
            avg=(tokens*fore).sum(1)/fore.sum(1).clamp_min(1)
            h=SIZE//16
            maps=(tokens@proj).transpose(1,2).reshape(-1,128,h,h)
            patches=F.avg_pool2d(maps*valid,2,2)/F.avg_pool2d(valid.float(),2,2).clamp_min(.01)
            outputs={'cls':feats[:,0].float(),'mean':avg,'patch':patches.flatten(2).transpose(1,2),'mask':F.avg_pool2d(valid.float(),2,2).flatten(1)>.25}
            for key,val in outputs.items():
                v=val.unflatten(0,(-1,2)).cpu().numpy()
                result[key].append(v if key=='mask' else v.astype(np.float16))
            if step%50==0:print(kind,step*8,len(ids),flush=True)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,image_id=ids,**{k:np.concatenate(v) for k,v in result.items()})
        tmp.replace(path)
        print(path,flush=True)

if __name__=='__main__':
    extract()
