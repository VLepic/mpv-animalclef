"""Verify same-day salamander images using local texture withheld from geometric fits."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import LoFTR

from experiments.graphs import META, OUT
from experiments.visual_recaptures import inputs

DEST=OUT/'196_salamander_capture_alignment'
CACHE=Path('/tmp/animalclef196-loftr-blocks-v1')
H,W=192,144
GRID=[]
for row in range(4):
    for column in range(3):
        x0,y0=column*(W//3),row*(H//4)
        yy,xx=np.mgrid[y0+5:y0+H//4-5:2,x0+5:x0+W//3-5:2]
        GRID.append((row,column,x0,y0,xx.ravel(),yy.ravel()))


def canonical(gray,mask):
    yy,xx=np.nonzero(mask)
    if len(xx)<20:
        return (np.zeros((H,W),np.uint8),)*2
    points=np.column_stack((xx,yy)).astype('float32')
    _,vec=np.linalg.eigh(np.cov(points.T))
    axis=vec[:,1]
    if axis[1]<0:
        axis=-axis
    rotation=cv2.getRotationMatrix2D(((gray.shape[1]-1)/2,(gray.shape[0]-1)/2),
                                     np.degrees(np.arctan2(axis[1],axis[0]))-90,1.)
    coords=points@rotation[:,:2].T+rotation[:,2]
    lo=coords.min(axis=0)-2
    extent=coords.max(axis=0)+2-lo
    rotation[:,2]-=lo
    rotation*=np.array([W,H])[:,None]/extent[:,None]
    image=cv2.warpAffine(gray,rotation,(W,H),flags=cv2.INTER_LINEAR)
    inside=cv2.warpAffine(mask,rotation,(W,H),flags=cv2.INTER_NEAREST)
    return image,inside


def representations(images,masks):
    gray,mask=map(np.stack,zip(*(canonical(im,m) for im,m in zip(images,masks,strict=True)),strict=True))
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(6,8))
    input_gpu=torch.tensor(np.stack([clahe.apply(im) for im in gray]),device='cuda')[:,None].float()/255
    fields=[]
    for im in gray:
        pixel=im.astype('float32')
        blur=[cv2.GaussianBlur(pixel,(0,0),s) for s in (.85,2.4,6.)]
        fields.append(np.stack([blur[0]-blur[1],blur[1]-blur[2]]))
    return input_gpu,mask,np.stack(fields)


def corr(a,b):
    a=a-a.mean()
    b=b-b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/norm) if norm>len(a)*.5 else -1.


def region_fit(p,q,x0,y0):
    inside=(p[:,0]>=x0)&(p[:,0]<x0+W//3)&(p[:,1]>=y0)&(p[:,1]<y0+H//4)
    dist=np.sum((p-np.array([x0+W/6,y0+H/8],dtype='float32'))**2,axis=1)
    outside=np.flatnonzero(~inside & (dist<80**2))
    if len(outside)<6:
        return None
    keep=outside[np.argsort(dist[outside],kind='stable')[:48]]
    mat,agree=cv2.estimateAffinePartial2D(p[keep],q[keep],method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=500)
    if mat is None or agree.sum()<6 or not .55<=np.linalg.norm(mat[0,:2])<=1.7:
        return None
    return mat


def patch_score(f0,f1,m0,m1,mat,x,y):
    keep=m0[y,x]>0
    if keep.sum()<60:
        return None
    x,y=x[keep],y[keep]
    p=np.column_stack((x,y)).astype('float32')
    q=np.rint(p@mat[:,:2].T+mat[:,2]).astype(int)
    gx,gy=q.T
    ok=(gx>=6)&(gx<W-6)&(gy>=6)&(gy<H-6)
    gx,gy,x,y=gx[ok],gy[ok],x[ok],y[ok]
    shifts=((0,0),(6,0),(-6,0),(0,6),(0,-6))
    overlap=np.ones(len(x),bool)
    for dx,dy in shifts:
        overlap&=(m1[gy+dy,gx+dx]>0)
    if overlap.sum()<60:
        return None
    gx,gy,x,y=gx[overlap],gy[overlap],x[overlap],y[overlap]
    fine=corr(f0[0,y,x],f1[0,gy,gx])
    coarse=corr(f0[1,y,x],f1[1,gy,gx])
    if fine < .72 or coarse < .75:
        return None
    rival=max(corr(f0[0,y,x],f1[0,gy+dy,gx+dx]) for dx,dy in shifts[1:])
    return (fine,coarse,fine-rival) if fine-rival>=.15 else None


def verify(points,m0,m1,f0,f1):
    p,q=points
    if len(p)<12:
        return 0,0,0,0.
    i,j=np.rint(p).astype(int).T
    u,v=np.rint(q).astype(int).T
    bounded=(i>=0)&(i<W)&(j>=0)&(j<H)&(u>=0)&(u<W)&(v>=0)&(v<H)
    ids=np.flatnonzero(bounded)
    eligible=ids[(m0[j[ids],i[ids]]>0)&(m1[v[ids],u[ids]]>0)]
    p,q=p[eligible],q[eligible]
    if len(p)<12:
        return 0,0,0,0.
    mat,agree=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=500)
    if mat is None or agree.sum()<12:
        return 0,0,0,0.
    n=int(agree.sum())
    confirmed=[]
    for r,c,x0,y0,xx,yy in GRID:
        local=region_fit(p,q,x0,y0)
        if local is not None:
            hit=patch_score(f0,f1,m0,m1,local,xx,yy)
            if hit is not None:
                confirmed.append((r,c,hit[0]))
    return n,len(confirmed),len({r for r,c,s in confirmed}),sum(s for r,c,s in confirmed)


def verify_pair(job,masks,fields):
    i,j,forward,back=job
    options=[]
    for flipped,points in enumerate((forward,back)):
        mask,field=masks[j],fields[j]
        if flipped:
            mask,field=mask[::-1,::-1],field[:,::-1,::-1]
        n,cells,rows,strength=verify(points,masks[i],mask,fields[i],field)
        options.append((cells>=2 and rows>=2, cells>=3 and rows>=2, cells, strength, rows, n, flipped))
    return max(options)


@torch.inference_mode()
def dense_matches(model,data,block):
    jobs=[]
    for offset in range(0,len(block),8):
        batch=block[offset:offset+8]
        i,j=batch.T
        image,partner=data[i],data[j]
        orientations=[]
        for flipped in (False,True):
            output=model({'image0':image,'image1':partner.flip((-2,-1)) if flipped else partner})
            pts0,pts1,ids=[output[k].cpu().numpy() for k in ('keypoints0','keypoints1','batch_indexes')]
            orientations.append([(pts0[ids==idx],pts1[ids==idx]) for idx in range(len(batch))])
        jobs.extend(zip(i,j,*orientations,strict=True))
    return jobs


def main():
    keys,images,masks=inputs('salamander')
    dates=META.date.loc[keys]
    known=dates.notna().to_numpy()
    keys,images,masks=keys[known],images[known],masks[known]
    dates=dates[known]
    pairs=sorted((int(i),int(j)) for indices in dates.groupby(dates).indices.values() for i,j in combinations(indices,2))
    assert len(pairs)==22271
    pairs=np.asarray(pairs)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model=LoFTR('outdoor').eval().cuda()
    data,masks,fields=representations(images,masks)
    CACHE.mkdir(exist_ok=True)
    def finish(pending):
        if pending is None:
            return
        path,futures,block=pending
        values=[f.result() for f in futures]
        d=pd.DataFrame(values,columns=['strict','three','cells','strength','rows','inliers','flipped'])
        d['a'],d['b']=keys[block[:,0]],keys[block[:,1]]
        temp=path.with_suffix('.partial.csv')
        d.to_csv(temp,index=False)
        temp.replace(path)
    outputs=[]
    pending=None
    with ThreadPoolExecutor(4) as cpu:
        for idx,start in enumerate(range(0,len(pairs),256)):
            path=CACHE/f'{idx:03}.csv'
            outputs.append(path)
            if path.exists():
                continue
            block=pairs[start:start+256]
            jobs=dense_matches(model,data,block)
            finish(pending)
            pending=path,[cpu.submit(verify_pair,job,masks,fields) for job in jobs],block
            if idx%10==0:
                print('block',idx,len(pairs),flush=True)
        finish(pending)
    scores=pd.concat([pd.read_csv(x) for x in outputs],ignore_index=True)
    np.testing.assert_array_equal(scores[['a','b']].values,keys[pairs])
    assert not scores.duplicated(['a','b']).any()
    # Atomically publish the finished file for the independent transfer analysis.
    tmp=DEST/'selected.partial.csv'
    scores.to_csv(tmp,index=False)
    tmp.replace(DEST/'selected.csv')
    print('finished',len(scores),int(scores.strict.sum()),int(scores.three.sum()),flush=True)
    (DEST/'coverage.json').write_text(json.dumps({'photos':len(keys),'days':dates.nunique(),
                                                'same_day_pairs':len(scores)},indent=2)+'\n')


if __name__=='__main__':
    main()
