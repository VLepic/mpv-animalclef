"""Verify near-repeated views by registering the textured interior of both animal masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.graphs import META, NAMES, OUT, ROOT

DEST=OUT/'194_visual_recaptures'
CACHE=Path('/tmp/animalclef194-interior-v1')
SIDE=144
METRICS=('overlap','coarse','fine','strong_cells','weak_cells')


def extract(record, folder):
    im=cv2.imread(str(folder/record['rgb_path']),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    m=cv2.imread(str(folder/record['mask_path']),cv2.IMREAD_GRAYSCALE)
    x,y,u,v=record['crop_box']
    mask=cv2.resize(m[y:v,x:u],(SIDE,SIDE),interpolation=cv2.INTER_NEAREST)>127
    gray=cv2.resize(im,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
    mask=cv2.erode(mask.astype('uint8'),np.ones((7,7),np.uint8))
    return gray,mask


def inputs(kind):
    q=ROOT/'outputs'
    base=q/'salamander_ablation' if kind=='salamander' else q/'animal_sam_ablation'/NAMES[kind]
    root=Path(json.loads((base/'segmentation_manifest.json').read_text())['root'])
    records=sorted((r for r in json.loads((root/'records.json').read_text()) if r['status']=='sam_mask'),
                   key=lambda r:r['image_id'])
    keys=np.array([r['image_id'] for r in records])
    file=CACHE/f'{kind}.npz'
    if not file.exists():
        with ThreadPoolExecutor(4) as pool:
            samples=list(pool.map(partial(extract,folder=root),records))
        gray,mask=map(np.stack,zip(*samples,strict=True))
        CACHE.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix('.partial.npz')
        np.savez(tmp,keys=keys,gray=gray,mask=mask)
        tmp.replace(file)
    with np.load(file) as data:
        assert np.array_equal(keys,data['keys'])
        return keys.astype(int),data['gray'],data['mask']


def normal(v):
    return v / np.maximum(1e-8,np.linalg.norm(v,axis=1,keepdims=True))


def thumbnails(images,masks):
    result=[]
    for im,mask in zip(images,masks,strict=True):
        mean=(im*mask).sum()/max(1,mask.sum())
        v=(im.astype('float32')-mean)*mask
        result.append(cv2.resize(v,(20,20),interpolation=cv2.INTER_AREA))
    return np.stack(result)


def neighbours(keys,thumb,kind):
    with np.load(OUT/'62_reference_gallery'/kind/'miew.npz') as data:
        pos=pd.Index(data['image_id']).get_indexer(keys)
        assert (pos>=0).all()
        embedding=normal(data['vectors'][pos].astype('float32'))
    native=normal(thumb.reshape(len(keys),-1))
    flipped=normal(thumb[:,:,::-1].reshape(len(keys),-1))
    test=META.split.loc[keys].eq('test').to_numpy()
    candidates=set()
    for begin in range(0,len(keys),128):
        rows=np.arange(begin,min(begin+128,len(keys)))
        for matrix,k in ((embedding[rows]@embedding.T,4),
                         (np.maximum(native[rows]@native.T,native[rows]@flipped.T),3)):
            matrix[np.arange(len(rows)),rows]=-np.inf
            for pool in (np.flatnonzero(test),np.flatnonzero(~test)):
                sub=matrix[:,pool]
                chosen=pool[np.argpartition(-sub,k-1,axis=1)[:,:k]]
                candidates.update((min(i,j),max(i,j)) for i,neighbors in zip(rows,chosen,strict=True) for j in neighbors if i!=j)
    return sorted(candidates), native, flipped


def feature(image, mask):
    detector=cv2.ORB_create(nfeatures=200,edgeThreshold=8,fastThreshold=12)
    pts,desc=detector.detectAndCompute(image,(mask*255).astype('uint8'))
    if desc is None:
        desc=np.empty((0,32),dtype=np.uint8)
    field=image.astype('float32')
    smooth=cv2.GaussianBlur(field,(0,0),1.)
    fine=smooth-cv2.GaussianBlur(field,(0,0),2.6)
    coarse=cv2.GaussianBlur(field,(0,0),2.)-cv2.GaussianBlur(field,(0,0),7.)
    return (np.array([p.pt for p in pts],dtype='float32').reshape(-1,2),desc,
            np.dstack([coarse,fine,mask]).astype('float32'))


def transform(left,right):
    p,ds,_=left
    q,dt,_=right
    if min(len(ds),len(dt))<8:
        return None
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    forward=matcher.knnMatch(ds,dt,k=2)
    reverse={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(dt,ds,k=2) if m.distance < .83*n.distance}
    pairs=[(m.queryIdx,m.trainIdx) for m,n in forward if m.distance<.83*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    if len(pairs)<6:
        return None
    a,b=np.array(pairs).T
    affine,inside=cv2.estimateAffinePartial2D(q[b],p[a],method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=600)
    if affine is None or inside.sum()<6 or not .55<=np.linalg.norm(affine[0,:2])<=1.8:
        return None
    return affine


def corr(a,b):
    # Both bandpass fields have near-zero means, but a small patch need not.
    x=a-a.mean()
    y=b-b.mean()
    norms=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.dot(x,y) / norms) if norms>len(x)*.25 else 0.


def photometry(left,right,affine):
    source_area=right[:,:,2].sum()
    if affine is not None:
        right=cv2.warpAffine(right,affine,(SIDE,SIDE),flags=cv2.INTER_LINEAR)
        source_area*=abs(np.linalg.det(affine[:,:2]))
    valid=(left[:,:,2]>.99)&(right[:,:,2]>.99)
    pixels=valid.sum()
    if pixels<100:
        return (0.,0.,0.,0,0)
    # Include source pixels which were moved outside the target frame.
    coverage=pixels/max(float(left[:,:,2].sum()),right[:,:,2].sum(),source_area,1.)
    if coverage<.38:
        return (coverage,0.,0.,0,0)
    small=valid[::3,::3]
    rough=corr(left[::3,::3,0][small],right[::3,::3,0][small])
    if rough<.57:
        return (coverage,rough,0.,0,0)
    coarse=corr(left[:,:,0][valid],right[:,:,0][valid])
    fine=corr(left[:,:,1][valid],right[:,:,1][valid])
    if fine<.47:
        return (coverage,coarse,fine,0,0)
    local=[]
    for r in range(0,SIDE,SIDE//4):
        for c in range(0,SIDE,SIDE//4):
            block=(slice(r,r+SIDE//4),slice(c,c+SIDE//4))
            keep=valid[block]
            if keep.sum()>=100:
                local.append(corr(left[block][:,:,1][keep],right[block][:,:,1][keep]))
    return coverage,coarse,fine,int(np.sum(np.array(local)>=.75)),int(np.sum(np.array(local)>=.60))


def gates(v):
    cov,coarse,fine,strong,weak=v
    return (cov>=.50 and coarse>=.85 and fine>=.70 and strong>=3,
            cov>=.40 and coarse>=.70 and fine>=.50 and weak>=2)


def inspect(pair,*,views,native,flipped,keys):
    i,j=pair
    mirror=int(np.dot(native[i],flipped[j])>np.dot(native[i],native[j]))
    left,right=views[0][i],views[mirror][j]
    affine=transform(left,right)
    options=[]
    for mode,mat in [('crop',None),('registered',affine)]:
        if mode=='registered' and mat is None:
            continue
        observed=photometry(left[2],right[2],mat)
        strict,loose=gates(observed)
        options.append(((strict,loose,observed[1]+observed[2]),mode,observed))
    (strict,loose,_),mode,measure=max(options,key=lambda item:item[0])
    return (keys[i],keys[j],mirror,mode,*measure,strict,loose)


def run(kind):
    cv2.setNumThreads(1)
    keys,images,masks=inputs(kind)
    print(kind,'images',len(keys),flush=True)
    thumb=thumbnails(images,masks)
    candidates,native,flipped=neighbours(keys,thumb,kind)
    print(kind,'candidates',len(candidates),flush=True)
    with ThreadPoolExecutor(3) as pool:
        views=[]
        for flip in (False,True):
            def describe(i):
                im,mask=images[i],masks[i]
                return feature(np.ascontiguousarray(im[:,::-1]),np.ascontiguousarray(mask[:,::-1])) if flip else feature(im,mask)
            views.append(list(pool.map(describe,range(len(keys)))))
        records=list(pool.map(partial(inspect,views=views,native=native,flipped=flipped,keys=keys),candidates))
    scores=pd.DataFrame(records,columns=['a','b','mirror','mode',*METRICS,'strict','loose'])
    scores.to_csv(DEST/f'{kind}_pairs.csv.gz',index=False)
    summary=dict(photos=len(keys),candidate_pairs=len(scores),strict=int(scores.strict.sum()),loose=int(scores.loose.sum()))
    (DEST/f'{kind}_coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(kind,summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=list(NAMES))
    run(parser.parse_args().kind)
