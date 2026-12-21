"""Align dorsal pigment with the two parotoid glands and compare visible patches."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.salamander_gland import local as gland
from experiments.graphs import META, OUT

DEST = OUT/'106_salamander_dorsal_landmarks'
# Four stripes, with margin available for the registration search.
XCOORD = (np.arange(43,dtype='f')-21)/16
YCOORD = (np.arange(89,dtype='f')-20)/16


def patch(key):
    cv2.setNumThreads(1)
    result = gland.selected_gland(key,'top',paired=True)
    shape = (len(YCOORD),len(XCOORD))
    empty = np.zeros(shape,np.float32)
    if result is None:
        return key,empty,empty,(False,0.,0.,0.)
    gray,_,scale,right,left = result
    a,b = right[1],left[1]
    gap = np.linalg.norm(a-b)
    middle = (a+b)/2
    across = (a-b)/gap
    down = np.array([-across[1],across[0]])
    # The right gland was selected by the sign of the dorsal landmark pair.
    body = (gray>13).astype('f')
    moments = cv2.moments(body)
    center = np.array([moments['m10'],moments['m01']])/max(1.,moments['m00'])
    if (center-middle)@down<0:
        down = -down
    rec = gland.RECORDS[key]
    pigment = cv2.imread(str(gland.SEG/rec['spot_path']),0)
    pigment = cv2.resize(pigment,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_AREA).astype('f')/255
    # Suppress single-pixel mask variation at the observed physical scale.
    pigment = cv2.GaussianBlur(pigment,(0,0),max(.6,gap/42))
    xy = middle + gap*(XCOORD[None,:,None]*across + YCOORD[:,None,None]*down)
    x,y = np.moveaxis(xy.astype('f'),2,0)
    visible = cv2.remap(body,x,y,cv2.INTER_LINEAR)
    colors = cv2.remap(pigment,x,y,cv2.INTER_LINEAR)
    return key,colors,visible,(True,gap/scale,min(right[0],left[0]),min(len(right[5]),len(left[5])))


def extract():
    path = DEST/'patches.npz'
    if not path.exists():
        ids = META.index[META.dataset.eq('SalamanderID2025') & META.orientation.eq('top')]
        with ProcessPoolExecutor(5) as pool:
            result = list(pool.map(patch,ids,chunksize=4))
        keys,pigments,visibility,quality = zip(*result,strict=True)
        np.savez_compressed(path,image_id=keys,pigment=np.stack(pigments),visible=np.stack(visibility))
        pd.DataFrame(quality,columns=['paired','gap_pixels','strength','fewer_dots'],
                     index=pd.Index(keys,name='image_id')).to_csv(DEST/'quality.csv')
    with np.load(path) as data:
        return data['image_id'],data['pigment'],data['visible']


def fields(image,visible,grid):
    import torch.nn.functional as F
    n = len(image)
    mask = F.grid_sample(visible,grid.expand(n,-1,-1,-1),align_corners=True)[:,0].flatten(1)
    mask = (mask>.88).float()
    color = F.grid_sample(image,grid.expand(n,-1,-1,-1),align_corners=True)[:,0].flatten(1)
    return mask,(mask*color),(mask*color.square())


@torch.inference_mode()
def similarities():
    ids,image,visible = extract()
    image = torch.from_numpy(image[:,None]).cuda()
    visible = torch.from_numpy(visible[:,None]).cuda()
    result = {}
    n = len(ids)
    for band,(start,end) in enumerate(((8,26),(26,42),(42,58),(58,74))):
        y,x = np.meshgrid(np.arange(start,end,2,dtype='f'),np.arange(6,37,2,dtype='f'),indexing='ij')
        mid = (start+end-1)/2
        def grid(xx,yy):
            raw = np.stack((2*xx/(len(XCOORD)-1)-1,2*yy/(len(YCOORD)-1)-1),axis=-1).astype('f')
            return torch.from_numpy(raw).cuda().unsqueeze(0)
        am,ac,aa = fields(image,visible,grid(x,y))
        size = am.sum(1)
        for flip in (False,True):
            best = torch.full((n,n),-2.,device=image.device)
            direct = torch.full_like(best,-2.)
            for stretch in (.85,1.,1.15):
                for dx in (-3,0,3):
                    for dy in (-3,0,3):
                        gx = 42-x if flip else x
                        bm,bc,bb = fields(image,visible,grid(gx+dx,mid+(y-mid)*stretch+dy))
                        common = am@bm.T
                        denominator = common.clamp_min(1.)
                        first,second,product = ac@bm.T,am@bc.T,ac@bc.T
                        va = (aa@bm.T-first.square()/denominator).clamp_min(0.)
                        vb = (am@bb.T-second.square()/denominator).clamp_min(0.)
                        ok = (common>=24)&(common>=.55*torch.maximum(size[:,None],bm.sum(1)))&(va>=.0064*denominator)&(vb>=.0064*denominator)
                        corr = (product-first*second/denominator)/(va*vb).clamp_min(.000001).sqrt()
                        value = torch.where(ok,corr.clamp(-1.,1.),-2.)
                        best = torch.maximum(best,value)
                        if stretch==1. and dx==0 and dy==0:
                            direct = value
            label = 'mirror' if flip else 'oriented'
            result[f'{label}{band}'] = torch.maximum(best,best.T).cpu().numpy()
            if not flip:
                result[f'fixed{band}'] = torch.maximum(direct,direct.T).cpu().numpy()
        print('band',band,flush=True)
    np.savez_compressed(DEST/'similarities.npz',image_id=ids,**result)


if __name__ == '__main__':
    similarities()
