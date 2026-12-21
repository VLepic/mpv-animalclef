"""Extract spatially balanced local texture descriptors on verified SAM crops."""
import json
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import Dataset, DataLoader

from experiments import graphs
from experiments.dense import REV

DEST = graphs.OUT/'64_lynx_patch_geometry'
SIZE = 384


class Regions(Dataset):
    def __init__(self):
        manifest = graphs.ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json'
        self.dir = Path(json.loads(manifest.read_text())['root'])
        self.items = json.loads((self.dir/'records.json').read_text())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, pos):
        rec = self.items[pos]
        canvas = np.zeros((SIZE,SIZE,3), np.uint8)
        mask = np.zeros((SIZE,SIZE), np.uint8)
        if rec['status']=='sam_mask':
            rgb = cv2.imread(str(self.dir/rec['rgb_path']))
            x,y,r,b = rec['crop_box']
            m = cv2.imread(str(self.dir/rec['mask_path']),0)[y:b,x:r]
            assert m.shape == rgb.shape[:2]
            scale = SIZE/max(m.shape)
            h,w = [max(1, round(n*scale)) for n in m.shape]
            cy,cx = (SIZE-h)//2,(SIZE-w)//2
            canvas[cy:cy+h,cx:cx+w] = cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)[:,:,::-1]
            mask[cy:cy+h,cx:cx+w] = cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)
        return int(rec['image_id']),canvas,mask


@torch.inference_mode()
def extract():
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    weights = graphs.OUT/'model_cache/models--timm--vit_large_patch16_dinov3.lvd1689m/snapshots'/REV/'model.safetensors'
    net = timm.create_model('vit_large_patch16_dinov3',pretrained=False,num_classes=0,img_size=SIZE)
    net.load_state_dict(load_file(str(weights)))
    net.cuda().eval()
    rng = torch.Generator().manual_seed(64)
    proj = torch.randn((2,1024,64),generator=rng).cuda()/8
    mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    loader = DataLoader(Regions(),batch_size=12,num_workers=5,pin_memory=True)
    ids, descriptors, locations, masks = [], [], [], []
    for batch,(keys,images,body) in enumerate(loader):
        x = images.permute(0,3,1,2).cuda().float()/255
        valid = F.avg_pool2d(body[:,None].cuda().float()/255,16,16)>.65
        with torch.autocast('cuda',dtype=torch.bfloat16):
            layers = net.forward_intermediates((x-mean)/std,indices=[8,17],output_fmt='NCHW',
                                               stop_early=True,intermediates_only=True)
        local = []
        for i,layer in enumerate(layers):
            tokens = (layer.float().permute(0,2,3,1)@proj[i]).permute(0,3,1,2)
            area = F.avg_pool2d(valid.float(),5,1,2).clamp_min(.04)
            local.append(tokens-F.avg_pool2d(tokens*valid,5,1,2)/area)
        # Select one strong foreground token per 2x2 cell to retain fur coverage.
        contrast = local[0].norm(dim=1,keepdim=True).masked_fill(~valid,-1)
        strength, key = F.max_pool2d(contrast,2,2,return_indices=True)
        d = torch.cat([F.normalize(z) for z in local],dim=1).flatten(2)
        which = key.flatten(2).expand(-1,d.shape[1],-1)
        d = F.normalize(d.gather(2,which),dim=1).transpose(1,2)
        ids.extend(keys.tolist())
        descriptors.append(d.half().cpu().numpy())
        locations.append(key.flatten(1).short().cpu().numpy())
        masks.append((strength.flatten(1)>0).cpu().numpy())
        if batch%80==0:
            print(batch*12,'/',len(loader.dataset),flush=True)
    expected = graphs.META.index[graphs.META.dataset.eq(graphs.NAMES['lynx'])]
    assert len(set(ids))==len(ids) and set(ids)==set(expected)
    np.savez(DEST/'regions.npz',image_id=ids,vectors=np.concatenate(descriptors),
             location=np.concatenate(locations),valid=np.concatenate(masks))
    print('regions complete',len(ids),flush=True)


if __name__ == '__main__':
    extract()
