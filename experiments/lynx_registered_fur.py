"""Verify same-flank lynx texture outside the cells used to estimate registration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.graphs import META, OUT, ROOT

DEST = OUT/'114_lynx_registered_fur'
DATA = Path('/data/animal-clef-26-zcu-fav')
DEV = OUT/'87_lynx_merge_compatibility'
PANEL = OUT/'84_lynx_full_panel'
SIZE = 288
FKEYS = ['matches','inliers','inlier_fraction','spread','folds','min_pixels','mean_corr','min_corr','mean_excess','min_excess']
FLANKS = ('left','right')


def image_data(job):
    key,record,folder = job
    src = cv2.imread(str(DATA/META.at[key,'path']),cv2.IMREAD_GRAYSCALE)
    x,y,r,b = record['crop_box']
    img = src[y:b,x:r]
    if record['status']=='sam_mask':
        body = cv2.imread(str(folder/record['mask_path']),0)[y:b,x:r]>0
        body &= img>5
    else:
        body = img>8
    scale = SIZE/max(img.shape)
    h,w = [max(1,round(n*scale)) for n in img.shape]
    offx,offy = (SIZE-w)//2,(SIZE-h)//2
    tile = np.zeros((SIZE,SIZE),np.uint8)
    mask = np.zeros_like(tile)
    tile[offy:offy+h,offx:offx+w] = cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
    mask[offy:offy+h,offx:offx+w] = cv2.resize(body.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)
    inside = cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,3)[1:-1,1:-1]>6
    local = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(6,6)).apply(tile)
    sift = cv2.SIFT_create(nfeatures=220,contrastThreshold=.015)
    kp,desc = sift.detectAndCompute(local,inside.astype('uint8')*255)
    if kp:
        xy = np.float32([p.pt for p in kp])
        desc = np.sqrt(desc/np.maximum(1.e-8,desc.sum(1,keepdims=True)))
    else:
        xy = np.empty((0,2),'f')
        desc = np.empty((0,128),'f')
    # The independent comparison uses a fixed regular grid on the original raw photo.
    gray = cv2.resize(tile,(96,96),interpolation=cv2.INTER_AREA).astype('f')/255
    seen = cv2.resize(inside.astype('f'),(96,96),interpolation=cv2.INTER_AREA)>.95
    high = gray-cv2.GaussianBlur(gray,(0,0),2)
    rms = np.sqrt(cv2.GaussianBlur(high**2,(0,0),4)+.0001)
    return key,xy,desc,(np.clip(high/rms,-3,3)*40).astype('int8'),seen


def prepare():
    rows=META[META.dataset.eq('LynxID2025') & META.orientation.isin(FLANKS)]
    folder=Path(json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root'])
    records={int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    path=DEST/'local.npz'
    if not path.exists():
        with ProcessPoolExecutor(5,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
            data=list(pool.map(image_data,[(k,records[k],folder) for k in rows.index],chunksize=12))
        ids,xy,desc,gray,seen=zip(*data,strict=True)
        starts=np.r_[0,np.cumsum([len(x) for x in xy])]
        tmp=path.with_suffix('.partial.npz')
        np.savez(tmp,ids=ids,starts=starts,xy=np.concatenate(xy),desc=np.concatenate(desc).astype('f2'),
                 gray=np.stack(gray),seen=np.packbits(np.stack(seen),axis=-1))
        tmp.replace(path)
    with np.load(path) as d:
        return (pd.Index(d['ids']),d['starts'],d['xy'],d['desc'].astype('f'),
                d['gray'],np.unpackbits(d['seen'],axis=-1).astype(bool))


def parents():
    out={}
    for role in ('train','cal'):
        out[role]=pd.read_csv(DEV/f'{role}_parent.csv',dtype={'final':str}).set_index('image_id').final
    for role in ('mixed','unseen','familiar','holdout','extra','test'):
        out[role]=pd.read_csv(PANEL/f'{role}_predictions.csv',dtype={'anonymous_agreement':str}).set_index('image_id').anonymous_agreement
    return out


def gallery(ids,starts,descriptors,fit):
    rng=np.random.default_rng(114)
    blocks=[]
    for i in ids.get_indexer(fit.intersection(ids)):
        n=starts[i+1]-starts[i]
        if n:blocks.append(descriptors[starts[i]+rng.choice(n,min(65,n),replace=False)])
    train=np.concatenate(blocks)
    model=MiniBatchKMeans(128,n_init=2,random_state=114,batch_size=2048).fit(train)
    words=np.concatenate([model.predict(chunk) for chunk in np.array_split(descriptors,32)])
    hist=np.zeros((len(ids),128),np.float32)
    for i in range(len(ids)):
        hist[i]=np.bincount(words[starts[i]:starts[i+1]],minlength=128)
    i=ids.get_indexer(fit.intersection(ids))
    weight=np.log((len(i)+1)/(1+(hist[i]>0).sum(0)))+1
    v=normalize(np.sqrt(hist)*weight.astype('f'))
    matrices={'words':v@v.T}
    for path,col,name in [(OUT/'62_reference_gallery/lynx/miew.npz','vectors','miew'),
                          (OUT/'60_species_lora/lynx/vectors.npz','adapted','lora')]:
        with np.load(path) as src:
            pos=pd.Index(src['image_id']).get_indexer(ids)
            assert pos.min()>=0
            v=normalize(src[col][pos])
            matrices[name]=v@v.T
    return matrices


def shortlist(keys,ids,matrices):
    edges=set()
    for side in FLANKS:
        take=keys[META.loc[keys].orientation.eq(side)]
        if len(take)<2:continue
        pos=ids.get_indexer(take)
        assert pos.min()>=0
        for sim in matrices.values():
            values=sim[np.ix_(pos,pos)].copy()
            np.fill_diagonal(values,-np.inf)
            depth=min(8,len(take)-1)
            near=np.argpartition(values,-depth,axis=1)[:,-depth:]
            a=np.repeat(pos,depth)
            b=pos[near.ravel()]
            edges.update(zip(np.minimum(a,b),np.maximum(a,b)))
    return sorted(edges)


def fold(xy):
    tile=np.floor(xy/(SIZE/4)).astype(int)
    return (tile[:,0]+tile[:,1])%2


def transform(x,y):
    if len(x)<4:return None,None
    mat,mask=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=400,confidence=.99)
    if mat is None or not .4<=np.linalg.norm(mat[0,:2])<=2.5:return None,None
    return mat,mask.ravel().astype(bool)


def correlation(a,b):
    a=a-a.mean()
    b=b-b.mean()
    return float((a@b)/max(1.e-5,np.linalg.norm(a)*np.linalg.norm(b)))


YY,XX=np.mgrid[0:96:2,0:96:2].astype('f')
CELLS=(XX//24+YY//24).astype(int)%2
INTERIOR=(np.minimum(XX%24,23-XX%24)>=2)&(np.minimum(YY%24,23-YY%24)>=2)


def heldout(x,y,src,dst,one,two,side):
    fit=fold(x)!=side
    mat,ok=transform(x[fit],y[fit])
    if mat is None or ok.sum()<4:return None
    mat=mat.astype(np.float32)
    gx=mat[0,0]*XX+mat[0,1]*YY+mat[0,2]/3
    gy=mat[1,0]*XX+mat[1,1]*YY+mat[1,2]/3
    keep=(CELLS==side)&INTERIOR&one[::2,::2]
    # Require the same valid pixels for the expected and all perturbed locations.
    fields=[]
    for dx,dy in [(0,0),(2,0),(-2,0),(0,2),(0,-2)]:
        mask=cv2.remap(two.astype('uint8'),gx+dx,gy+dy,cv2.INTER_NEAREST)>0
        keep &= mask
        fields.append(cv2.remap(dst,gx+dx,gy+dy,cv2.INTER_LINEAR))
    n=int(keep.sum())
    if n<50 or np.std(src[::2,::2][keep])<5:return None
    scores=[correlation(src[::2,::2][keep],v[keep]) for v in fields]
    return n,scores[0],scores[0]-max(scores[1:])


def verify(pair):
    i,j=pair
    a,b=slice(START[i],START[i+1]),slice(START[j],START[j+1])
    v=np.zeros(len(FKEYS),'f')
    if min(a.stop-a.start,b.stop-b.start)<4:return v
    matcher=cv2.BFMatcher()
    ab=matcher.knnMatch(DESC[a],DESC[b],k=2)
    ba=matcher.knnMatch(DESC[b],DESC[a],k=2)
    reverse={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.85*n.distance}
    hits=[(m.queryIdx,m.trainIdx) for m,n in ab if m.distance<.85*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    v[0]=np.log1p(len(hits))
    if len(hits)<4:return v
    first,second=np.asarray(hits).T
    x,y=XY[a][first],XY[b][second]
    mat,good=transform(x,y)
    if mat is None:return v
    v[1]=np.log1p(good.sum())
    v[2]=good.mean()
    if good.sum()>=4:
        v[3]=np.sqrt(min(cv2.contourArea(cv2.convexHull(z[good])) for z in (x,y)))/SIZE
    success=[]
    for k in (0,1):
        forward=heldout(x,y,GRAY[i],GRAY[j],SEEN[i],SEEN[j],k)
        reverse=heldout(y,x,GRAY[j],GRAY[i],SEEN[j],SEEN[i],k)
        if forward is not None and reverse is not None:
            success.append(np.minimum(forward,reverse))
    v[4]=len(success)
    if success:
        count,scores,margins=np.array(success).T
        v[5:]=[np.log1p(count.min()),scores.mean(),scores.min(),margins.mean(),margins.min()]
    return v


def main():
    import multiprocessing as mp
    global START,XY,DESC,GRAY,SEEN
    cv2.setNumThreads(1)
    ids,START,XY,DESC,pixels,SEEN=prepare()
    GRAY=pixels.astype('f')
    bases=parents()
    matrices=gallery(ids,START,DESC,bases['train'].index)
    tasks={k:shortlist(v.index,ids,matrices) for k,v in bases.items()}
    todo=sorted(set(chain.from_iterable(tasks.values())))
    print('unique candidate pairs',len(todo),flush=True)
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as workers:
        local=np.stack(list(workers.map(verify,todo,chunksize=48)))
    i,j=np.array(todo).T
    result=pd.DataFrame({'a':ids[i],'b':ids[j],**{k:m[i,j] for k,m in matrices.items()}})
    for k,name in enumerate(FKEYS):
        result[name]=local[:,k]
    index={pair:i for i,pair in enumerate(todo)}
    for role,edges in tasks.items():
        result.iloc[[index[e] for e in edges]].to_csv(DEST/f'{role}_pairs.csv.gz',index=False)


def check_alignment():
    ids,starts,xy,_,pixels,seen=prepare()
    train=pd.read_csv(DEV/'train_parent.csv').image_id
    idx=ids.get_indexer(train[train.isin(ids)])
    idx=idx[np.diff(starts)[idx]>30]
    rng=np.random.default_rng(114)
    records=[]
    for i in rng.choice(idx,min(30,len(idx)),replace=False):
        x=xy[starts[i]:starts[i+1]]
        mat=cv2.getRotationMatrix2D((48,48),8,1.)
        mat[:,2]+=[1,2]
        y=(x@mat[:,:2].T+3*mat[:,2]).astype('f')
        src=pixels[i].astype('f')
        target=cv2.warpAffine(src,mat,(96,96))
        mask=cv2.warpAffine(seen[i].astype('uint8'),mat,(96,96),flags=cv2.INTER_NEAREST)>0
        shifted=np.roll(target,7,axis=1)
        for side in (0,1):
            real=heldout(x,y,src,target,seen[i],mask,side)
            wrong=heldout(x,y,src,shifted,seen[i],mask,side)
            if real is not None and wrong is not None:
                records.append(dict(image_id=ids[i],half=side,aligned_corr=real[1],aligned_excess=real[2],
                                    shifted_corr=wrong[1],shifted_excess=wrong[2]))
    pd.DataFrame(records).to_csv(DEST/'synthetic_alignment.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-alignment',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=2,user_api='blas'):
        if args.check_alignment:
            check_alignment()
        else:
            main()
