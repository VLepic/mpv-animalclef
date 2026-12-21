"""Cross-register the skin behind the right gland, with the opposite side as a decoy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.salamander_gland import local as gland
from experiments.graphs import META, OUT

DEST=OUT/'191_salamander_neck_registration'
ROWS,COLS=52,64
LONG=np.linspace(-2.45,-.54,COLS,dtype='f')
SIDE=np.linspace(-1.85,1.85,ROWS,dtype='f')
Y,X=np.meshgrid(SIDE,LONG,indexing='ij')
POSES=list(product((-.12,0.,.12),(-.28,0.,.28),(.84,1.,1.16),(.72,1.,1.35)))
FIELDS=('edge_fit','edge_check','weak_edge','skin_check','weak_skin','coverage','agreement')
ZERO=np.zeros((ROWS,COLS,3),'uint8')


def strip(rgb,gray,region,sign,mid=None,outer=None):
    _,center,span,mat,_,_=region
    forward=mat[0,:2]/np.linalg.norm(mat[0,:2])
    outward=sign*np.array([-forward[1],forward[0]])
    xy=(center+span[0]*X[:,:,None]*forward+span[1]*Y[:,:,None]*outward).astype('f')
    u,v=xy[:,:,0],xy[:,:,1]
    b,g,r=np.moveaxis(cv2.remap(rgb,u,v,cv2.INTER_LINEAR).astype('f'),2,0)
    # Continuous chromatic opponency from the original color image.
    color=((.55*r+.45*g-b)/(20+(r+g+b)/3)).clip(0,1.6)
    tile=cv2.remap(gray,u,v,cv2.INTER_LINEAR).astype('f')
    body=cv2.remap((rgb.max(2)>15).astype('uint8'),u,v,cv2.INTER_LINEAR)
    if mid is not None:
        body[((xy-mid)@outer)<0]=0
    body=cv2.erode(body,np.ones((7,7),'uint8'))
    # A two-scale residual emphasizes pigment boundaries and fine skin detail separately.
    def residual(field,narrow,wide,floor):
        low=cv2.GaussianBlur(field,(0,0),narrow)-cv2.GaussianBlur(field,(0,0),wide)
        amplitude=np.sqrt(cv2.GaussianBlur(low*low,(0,0),3)+floor**2)
        return np.rint(127.5+48*(low/amplitude).clip(-2.65,2.65)).astype('uint8')
    return np.stack((residual(color,.65,2.6,.105),residual(tile,.55,1.55,5.),255*body),axis=2)


def extract_one(task):
    cv2.setNumThreads(1)
    key,view=task
    item=gland.selected_gland(int(key),view,paired=(view=='top'))
    if item is None:
        return key,ZERO,ZERO
    gray,_,scale,first,*other=item
    rec=gland.RECORDS[key]
    rgb=cv2.imread(str(gland.SEG/rec['rgb_path']))
    rgb=cv2.resize(rgb,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_AREA)
    if view=='right':
        return key,strip(rgb,gray,first,1),ZERO
    second=other[0]
    middle=(first[1]+second[1])/2
    outward=first[1]-second[1]
    return key,strip(rgb,gray,first,1,middle,outward),strip(rgb,gray,second,-1,middle,-outward)


def extract():
    rows=META[META.dataset.eq('SalamanderID2025') & META.orientation.isin(['top','right'])]
    with ProcessPoolExecutor(5) as pool:
        result=list(pool.map(extract_one,rows.orientation.items(),chunksize=4))
    ids,images,decoys=zip(*result,strict=True)
    primary=np.stack(images)
    others=np.stack(decoys)
    np.savez_compressed(DEST/'strips.npz',ids=ids,primary=primary,opposite=others)
    pd.DataFrame(dict(image_id=ids,view=rows.orientation.to_numpy(),visible=(primary[:,:,:,2]>0).mean((1,2)),
                      opposite=(others[:,:,:,2]>0).mean((1,2)))).to_csv(DEST/'coverage.csv',index=False)
    print('extracted',len(rows),flush=True)


def setup(device):
    # All endpoints stay beyond the rear of the gland even at the largest displacement.
    y,x=np.meshgrid(np.arange(12,40,2),np.arange(12,52,2),indexing='ij')
    half=(x//8+y//8)%2==0
    return (torch.tensor(x,device=device),torch.tensor(y,device=device),
            torch.tensor(half.ravel(),device=device))


def sample(images,x,y,pose):
    dx,dy,sx,sy=pose
    xc=(x-31.5)*sx+31.5+dx/(LONG[1]-LONG[0])
    yc=(y-25.5)*sy+25.5+dy/(SIDE[1]-SIDE[0])
    grid=torch.stack((2*xc/(COLS-1)-1,2*yc/(ROWS-1)-1),dim=-1).to(images.dtype)
    values=torch.nn.functional.grid_sample(images,grid.expand(len(images),-1,-1,-1),align_corners=True).flatten(2)
    return values


def normalize(values,selected):
    a=values[:,:,selected]
    mask=(a[:,2]>.995).float()
    # Ignore pixels whose interpolation crosses the body or the dorsal midline.
    channels=(a[:,:2]-127.5)/48
    return mask,channels*mask[:,None,:]


def compare(source,target,poses=POSES):
    x,y,half=setup(source.device)
    fixed=sample(target,x,y,(0.,0.,1.,1.))
    fixed=[normalize(fixed,h) for h in (half,~half)]
    shape=(2,len(source),len(target))
    best=torch.full(shape,-2.,device=source.device)
    checks=torch.zeros_like(best)
    skin=torch.zeros_like(best)
    coverage=torch.zeros_like(best)
    pose_index=torch.zeros_like(best,dtype=torch.int16)
    for n,pose in enumerate(poses):
        warped=sample(source,x,y,pose)
        measures=[]
        for h,(b,vb) in zip((half,~half),fixed,strict=True):
            a,va=normalize(warped,h)
            overlap=a@b.T
            frac=overlap/h.sum()
            def correlation(k):
                u,v=va[:,k],vb[:,k]
                num=u@v.T
                scale=((u.square()@b.T)*(a@v.square().T)).clamp_min(.001).sqrt()
                # Suppress near-constant or nearly invisible pigment patches.
                return (num/scale).clamp(-1,1),scale
            edge,energy=correlation(0)
            texture,_=correlation(1)
            valid=(frac>=.35)&(energy>=.035*overlap)
            measures.append((edge,texture,frac,valid))
        for k in (0,1):
            alignment=measures[k][0]
            other=measures[1-k]
            win=(alignment>best[k])&measures[k][3]&other[3]
            best[k]=torch.where(win,alignment,best[k])
            checks[k]=torch.where(win,other[0],checks[k])
            skin[k]=torch.where(win,other[1],skin[k])
            coverage[k]=torch.where(win,other[2],coverage[k])
            pose_index[k]=torch.where(win,n,pose_index[k])
    valid=(best>-1.5).all(0)
    tables=torch.tensor(poses,device=source.device)
    params=tables[pose_index.long()]
    agreement=1/(1+(params[0]-params[1]).abs().sum(-1))
    outputs=(best.mean(0),checks.mean(0),checks.amin(0),skin.mean(0),skin.amin(0),coverage.amin(0),agreement)
    return torch.stack([torch.where(valid,v,0) for v in outputs],-1).cpu().numpy()


def tensor(a,device):
    t=torch.tensor(a,device=device,dtype=torch.float).permute(0,3,1,2).contiguous()
    t[:,2]/=255
    return t


@torch.inference_mode()
def measure():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(3)
    with np.load(DEST/'strips.npz') as data:
        ids=pd.Index(data['ids'])
        top=META.orientation.loc[ids].eq('top').to_numpy()
        primary=data['primary']
        side=tensor(primary[~top],device)
        result={}
        for name,images in [('right',primary[top]),('wrong',data['opposite'][top])]:
            parts=[]
            for start in range(0,len(images),128):
                parts.append(compare(tensor(images[start:start+128],device),side))
            result[name]=np.concatenate(parts).astype('float16')
            print(name,result[name].shape,flush=True)
        np.savez_compressed(DEST/'registration.npz',top=ids[top],right_ids=ids[~top],**result)
        visible_area=(primary[top,:,:,2]>0).mean((1,2))
        test=primary[top][np.argsort(-visible_area,kind='stable')[:32]]
        assert len(test)==32
        # Translate the original whole strip and separately permute intensity within visible skin.
        shifted=np.roll(test,(2,4),axis=(1,2))
        rng=np.random.default_rng(191)
        scrambled=test.copy()
        for ex in scrambled:
            inside=ex[:,:,2]>0
            values=ex[:,:,:2][inside]
            ex[:,:,:2][inside]=values[rng.permutation(len(values))]
        synthetic=[]
        for label,target in [('same',test),('shifted',shifted),('scrambled',scrambled)]:
            v=compare(tensor(test,device),tensor(target,device),[(0,0,1,1),
               (-4*float(LONG[1]-LONG[0]),-2*float(SIDE[1]-SIDE[0]),1,1)])
            score=v[np.arange(32),np.arange(32)]
            for i,rec in enumerate(score):
                synthetic.append(dict(probe=i,transform=label,**dict(zip(FIELDS,rec,strict=True))))
        pd.DataFrame(synthetic).to_csv(DEST/'synthetic.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['extract','measure'])
    {'extract':extract,'measure':measure}[parser.parse_args().action]()
