"""Find distinctive ventral features against every other photo in the same panel."""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.lizard_dense_belly import ROLES,OUT,raw_image,sources

DEST = OUT/'127_lizard_population_spots'
VIEWS = ((1.,1.,256),(1/1.55,1.,160),(1.,1/1.55,160))
COUNT = sum(v[-1] for v in VIEWS)


def keypoints(gray,dist,sx,sy,budget):
    w,h = round(gray.shape[1]*sx),round(gray.shape[0]*sy)
    # Pixel-centre conversion follows the actual integer image dimensions.
    sx,sy = w/gray.shape[1],h/gray.shape[0]
    view = cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA)
    kd = cv2.SIFT_create(nfeatures=0,contrastThreshold=.015)
    pts,desc = kd.detectAndCompute(view,None)
    if not pts:
        return np.empty((0,2),'f'),np.empty((0,128),'f')
    xy = (np.array([p.pt for p in pts])+.5)/np.array([sx,sy])-.5
    x,y = np.rint(xy).astype(int).T
    size = np.array([p.size for p in pts])/min(sx,sy)
    ok = dist[y,x]>=np.maximum(max(6.,dist.max()*.20),1.8*size)
    rows = np.flatnonzero(ok)
    strength = np.array([p.response for p in pts])
    rows = rows[np.argsort(-strength[rows],kind='stable')]
    unique,selected,limits = set(),[],{}
    for k in rows:
        loc = (int(round(xy[k,0]/3)),int(round(xy[k,1]/3)))
        cell = (x[k]//32,y[k]//32)
        if loc in unique or limits.get(cell,0)>=10:
            continue
        selected.append(k)
        unique.add(loc)
        limits[cell] = limits.get(cell,0)+1
        if len(selected)>=budget:
            break
    d = desc[selected].astype('f')
    rootsift = np.sqrt(d/np.maximum(1.,d.sum(axis=1,keepdims=True)))
    return xy[selected].astype('f'),rootsift


def prepare(role,destination=DEST,ids=None):
    if ids is None:
        ids = sources(role).index
    xy = np.zeros((len(ids),COUNT,2),'f')
    vec = np.zeros((len(ids),COUNT,128),'float16')
    counts = []
    clahe = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    for i,key in enumerate(ids):
        rgb,mask = raw_image(key,role)
        gray = clahe.apply(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
        distance = cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
        blocks = [keypoints(gray,distance,*view) for view in VIEWS]
        points = np.concatenate([p for p,d in blocks])
        n = len(points)
        assert n>0
        xy[i,:n] = points
        vec[i,:n] = np.concatenate([d for p,d in blocks])
        counts.append(n)
    np.savez(destination/f'{role}_spots.npz',ids=ids.to_numpy(dtype=str),xy=xy,vec=vec,n=counts)
    print(role,'features per image',min(counts),np.median(counts),max(counts),flush=True)


def votes(role,destination=DEST):
    with np.load(destination/f'{role}_spots.npz') as data:
        vectors = torch.as_tensor(data['vec'],device='cuda')
        counts = data['n']
    n,k,_ = vectors.shape
    blocks,weights = [],[]
    bank = vectors.transpose(1,2).contiguous()
    for i,count in enumerate(counts):
        v = vectors[i,:count]
        val,loc = torch.matmul(v,bank).max(dim=2)
        val[i,:] = -1.
        top,images = val.T.topk(6,dim=1)
        reference = (1.-top[:,5:].float()).clamp(min=1e-5)
        strength = torch.log(reference/(1.-top[:,:5].float()).clamp(min=1e-5)).clamp(min=0.)
        j = images[:,:5].T
        u = torch.arange(count,device='cuda').expand_as(j)
        target = loc[j,u]
        ind = torch.stack((torch.full_like(j,i),j,u,target),dim=-1).cpu().numpy().reshape(-1,4)
        weight = strength.T.cpu().numpy().ravel()
        blocks.append(ind[weight>0].astype('uint16'))
        weights.append(weight[weight>0].astype('float16'))
    pairs = np.concatenate(blocks)
    weights = np.concatenate(weights)
    assert (pairs[:,0]!=pairs[:,1]).all() and (weights>0).all()
    np.savez_compressed(destination/f'{role}_votes.npz',index=pairs,weight=weights)
    print(role,'directed local votes',len(weights),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','votes'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for r in ROLES:
        (prepare if args.stage=='prepare' else votes)(r)
