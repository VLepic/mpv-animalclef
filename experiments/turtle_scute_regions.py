"""Find compact, dark scale interiors in segmented head photographs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize

from experiments.turtle_scute_data import DEST, OLD

WIDTH, TRIANGLES = 40,96


def regions(color,body):
    gray = cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
    if min(gray.shape)<14 or body.sum()<180:
        return np.empty((0,5),np.float32)
    scale = min(2.,256/max(gray.shape))
    w,h = max(1,round(gray.shape[1]*scale)),max(1,round(gray.shape[0]*scale))
    gray = cv2.resize(gray,(w,h),interpolation=cv2.INTER_LINEAR)
    body = cv2.resize(body.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
    valid = cv2.distanceTransform(np.pad(body.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]>2.
    area = int(body.sum())
    gray[~body] = int(np.median(gray[body]))
    light = cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(gray)
    blur = cv2.GaussianBlur(light,(0,0),max(2.,max(w,h)/18))
    detail = np.clip(light.astype(float)-blur+128,0,255).astype('uint8')
    mser = cv2.MSER_create(4,max(12,round(area*.0015)),max(24,round(area*.12)),.40,.12)
    candidates = []
    for channel in (light,detail):
        zones,boxes = mser.detectRegions(channel)
        for pts,(x,y,ww,hh) in zip(zones,boxes,strict=True):
            if min(ww,hh)<4 or min(ww,hh)<.36*max(ww,hh):
                continue
            px,py = pts.T
            if not valid[py,px].all():
                continue
            n = len(pts)
            if n/(ww*hh)<.42:
                continue
            hull = cv2.convexHull(pts)
            perimeter = cv2.arcLength(hull,True)
            if perimeter<=0 or n/(cv2.contourArea(hull)+perimeter/2+1)<.78:
                continue
            x0,y0 = max(0,x-3),max(0,y-3)
            local = np.zeros((min(h,y+hh+3)-y0,min(w,x+ww+3)-x0),np.uint8)
            local[py-y0,px-x0] = 1
            ring = (cv2.dilate(local,np.ones((5,5),np.uint8))>0)&(local==0)
            if not ring.any():
                continue
            values = light[y0:y0+local.shape[0],x0:x0+local.shape[1]]
            contrast = float(values[ring].mean()-values[local>0].mean())
            if contrast<5:
                continue
            cx,cy = pts.mean(axis=0)
            xy = pts-[cx,cy]
            eigen = np.linalg.eigvalsh(xy.T@xy/n)
            aspect = np.sqrt(max(eigen[0],0)/max(eigen[1],1.e-6))
            if aspect<.30:
                continue
            priority = min(contrast,50)*np.sqrt(aspect)*min(1.,np.sqrt(n/38))
            candidates.append((priority,cx,cy,n,aspect,contrast))
    maximum = max(w,h)
    accepted = []
    for _,x,y,n,aspect,contrast in sorted(candidates,reverse=True):
        if any((x-xx)**2+(y-yy)**2<(.42*(np.sqrt(n)+np.sqrt(nn)))**2 for xx,yy,nn,_,_ in accepted):
            continue
        accepted.append((x,y,n,aspect,contrast))
        if len(accepted)==WIDTH:
            break
    out = np.asarray(accepted,dtype='f').reshape(-1,5)
    out[:,:2] /= maximum
    out[:,2] = np.log(np.maximum(1,out[:,2])/maximum**2)
    return out


def triangles(points):
    if len(points)<3:
        return [],[]
    xy = points[:,:2]
    d = cdist(xy,xy)
    chosen = set()
    for i,neighbors in enumerate(np.argsort(d,axis=1,kind='stable')):
        for j,k in combinations(neighbors[1:6],2):
            chosen.add(tuple(sorted((i,int(j),int(k)))))
    packed = []
    for ids in sorted(chosen):
        a,b,c = ids
        sides = np.array([d[b,c],d[c,a],d[a,b]])
        order = np.argsort(sides)
        lens = sides[order]
        ix = np.array(ids)[order]
        u,v = xy[ix[1]]-xy[ix[0]],xy[ix[2]]-xy[ix[0]]
        cross = u[0]*v[1]-u[1]*v[0]
        if lens[0]<.24*lens[2] or lens[0]<.035 or abs(cross)<.15*lens[2]**2:
            continue
        signature = [lens[0]/lens[2],lens[1]/lens[2],np.sign(cross),np.log(lens[2])]
        quality = min(abs(cross)/(lens[2]**2),.65)*min(lens[2],.30)*np.mean(points[ix,4].clip(0,40))
        packed.append((quality,ix,signature))
    top = sorted(packed,key=lambda r:-r[0])[:TRIANGLES]
    return [v[1] for v in top],[v[2] for v in top]


def extract(key):
    src = OLD/f'{key}.npz'
    if not src.is_file():
        src = DEST/'heads'/f'{key}.npz'
    with np.load(src) as data:
        points = regions(data['color'],data['mask'])
    tri,sign = triangles(points)
    return points,tri,sign


def main():
    photos = pd.read_csv(DEST/'photos.csv')
    ids = np.sort(photos.image_id.unique())
    n = len(ids)
    points = np.zeros((n,WIDTH,5),'f')
    triangles_ = np.zeros((n,TRIANGLES,3),'i')
    signatures = np.zeros((n,TRIANGLES,4),'f')
    counts = np.zeros((n,2),'i')
    hist = np.zeros((n,24),'f')
    with ProcessPoolExecutor(5,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
        for i,(p,t,s) in enumerate(pool.map(extract,ids,chunksize=8)):
            counts[i] = [len(p),len(t)]
            points[i,:len(p)] = p
            if len(t):
                triangles_[i,:len(t)],signatures[i,:len(s)] = t,s
            if len(p):
                h = np.histogram2d(p[:,2],p[:,3],bins=(6,4),range=((-7.5,-1.7),(.30,1.001)))[0]
                hist[i] = np.sqrt(h.ravel())
    np.savez_compressed(DEST/'regions.npz',ids=ids,points=points,triangles=triangles_,signatures=signatures,
                        counts=counts,hist=normalize(hist))
    pd.DataFrame({'image_id':ids,'regions':counts[:,0],'triangles':counts[:,1]}).to_csv(DEST/'region_counts.csv',index=False)
    print('Photos',len(ids),'with at least five regions',int((counts[:,0]>=5).sum()),flush=True)


if __name__=='__main__':
    main()
