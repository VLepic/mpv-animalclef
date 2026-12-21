"""Verify pigmentation outside the cells used to estimate a spatial transform."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.post40.salamanders import RECORDS, SEG
from experiments.graphs import META, OUT, ROOT
from experiments.local_reference import load

DEST = OUT/'70_pattern_registration'
CROPS = ROOT/'experiments/results/07_lizard_hsu_graph/crops'
L = 64
YY,XX = np.indices((L,L),dtype=np.float32)
GRID = np.stack((XX,YY),axis=2)
CELLS = ((XX//16+YY//16)%2).astype(int)
GEO = ['matched','geometric','spread']
PATTERN = ['folds','held_corr','specificity','both_corr','both_specificity']


def describe(task):
    kind,i = task
    cv2.setNumThreads(1)
    if kind=='salamander':
        rec=RECORDS[i]
        x,y,u,v = rec['crop_box']
        body = cv2.imread(str(SEG/rec['rgb_path']),cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(SEG/rec['mask_path']),0)[y:v,x:u]
        pigment = cv2.imread(str(SEG/rec['spot_path']),0)
    else:
        body = cv2.imread(str(CROPS/'body'/f'{i}.png'),0)
        mask = cv2.imread(str(CROPS/'body_mask'/f'{i}.png'),0)
    def square(img):
        scale = 384/max(img.shape)
        h,w = [max(1,round(n*scale)) for n in img.shape]
        out = np.zeros((384,384),img.dtype)
        top,left = (384-h)//2,(384-w)//2
        out[top:top+h,left:left+w] = cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
        return out
    gray=square(body)
    inside = square(mask)>160
    if kind=='salamander':
        signal = square(pigment).astype('f')/255
    else:
        smooth = cv2.GaussianBlur(gray.astype('f')/255,(0,0),1.7)
        weight = cv2.GaussianBlur(inside.astype('f'),(0,0),8)
        bg = cv2.GaussianBlur(smooth*inside,(0,0),8)/np.maximum(weight,.02)
        signal = np.maximum(0.,bg-smooth)
    safe = cv2.erode(inside.astype('uint8'),np.ones((11,11),'uint8'))>0
    pts,desc = cv2.SIFT_create(nfeatures=320,contrastThreshold=.015).detectAndCompute(gray,safe.astype('uint8')*255)
    xy = np.float32([k.pt for k in pts]).reshape(-1,2)/6
    feat = desc.astype('f') if pts else np.empty((0,128),'f')
    pigment64 = cv2.resize(signal*safe,(L,L),interpolation=cv2.INTER_AREA)
    mask64 = cv2.resize(safe.astype('f'),(L,L),interpolation=cv2.INTER_AREA)>.92
    return i,(xy,feat,pigment64,mask64)


def correlation(x,y):
    x=x-x.mean()
    y=y-y.mean()
    return float((x@y)/max(1.e-7,np.linalg.norm(x)*np.linalg.norm(y)))


def direction(src,dst,x,y):
    result = []
    fold = ((x[:,0]//16+x[:,1]//16)%2).astype(int)
    for k in range(2):
        u,v = x[fold==k],y[fold==k]
        if len(u)<4:
            continue
        t,m = cv2.estimateAffinePartial2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=.9,maxIters=500)
        if t is None or not (.5<=np.linalg.norm(t[:,0])<=2.0):
            continue
        hit = m.ravel().astype(bool)
        if hit.sum()<4:
            continue
        u,v = u[hit],v[hit]
        spread = min(cv2.contourArea(cv2.convexHull(z)) for z in [u,v])/(L*L)
        if spread<.008:
            continue
        warped = (GRID@t[:,:2].T+t[:,2]).astype('f')
        # Smooth residual displacement, estimated solely from the fitting cells.
        residual = v-u@t[:,:2].T-t[:,2]
        weights = np.exp(-((GRID[:,:,None,:]-u)**2).sum(axis=-1)/(2*9.**2))
        warped += (weights@residual/(weights.sum(axis=2)[:,:,None]+.5)).astype('f')
        def warp(field,dx,dy):
            return cv2.remap(field,warped[:,:,0]+dx,warped[:,:,1]+dy,cv2.INTER_LINEAR)
        good = src[3] & (CELLS!=k)
        overlaps = [good & (warp(dst[3].astype('f'),dx,dy)>.97) for dx,dy in ((0,0),(3,0),(-3,0),(0,3),(0,-3))]
        signals = []
        for (dx,dy),common in zip(((0,0),(3,0),(-3,0),(0,3),(0,-3)),overlaps,strict=True):
            if common.sum()<55:
                break
            signals.append(correlation(src[2][common],warp(dst[2],dx,dy)[common]))
        if len(signals)==5:
            result.append((len(u),np.sqrt(spread),signals[0],signals[0]-max(signals[1:])))
    return result


def spatial(one,two,x,y):
    result = {k:0. for k in GEO+PATTERN}
    result['matched']=np.log1p(len(x))
    if len(x)<4:
        return result
    matrix,mask = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=.9,maxIters=500)
    if matrix is None:
        return result
    accepted=mask.ravel().astype(bool)
    if accepted.sum()>=4:
        result['geometric']=np.log1p(accepted.sum())
        result['spread']=np.sqrt(min(cv2.contourArea(cv2.convexHull(z[accepted])) for z in (x,y)))/L
    checks=direction(one,two,x,y)+direction(two,one,y,x)
    if checks:
        scores=np.asarray(checks)
        result.update(folds=len(checks),held_corr=np.mean(scores[:,2]),specificity=np.mean(scores[:,3]),
                      both_corr=min(scores[:,2]),both_specificity=min(scores[:,3]))
    return result


def real_pair(one,two):
    x,a = one[:2]
    y,b = two[:2]
    i,j = [],[]
    if min(len(x),len(y))>=4:
        matcher=cv2.BFMatcher()
        fwd = matcher.knnMatch(a,b,k=2)
        rev = matcher.knnMatch(b,a,k=2)
        back={p.queryIdx:p.trainIdx for p,q in rev if p.distance<.85*q.distance}
        for p,q in fwd:
            if p.distance<.85*q.distance and back.get(p.trainIdx)==p.queryIdx:
                i.append(p.queryIdx)
                j.append(p.trainIdx)
    return spatial(one,two,x[i],y[j])


def synthetic(one,rng):
    xy,_,signal,mask=one
    angle,scale=rng.uniform(-14,14),rng.uniform(.83,1.05)
    t=cv2.getRotationMatrix2D((L/2,L/2),angle,scale)
    t[:,2]+=rng.uniform(-3,3,2)
    target_mask=cv2.warpAffine(mask.astype('f'),t,(L,L))>.95
    target=cv2.warpAffine(signal,t,(L,L))
    shift=int(rng.integers(6,12))
    # A translated pigment layer keeps the mask, control points and camera deformation.
    impostor=cv2.warpAffine(np.roll(signal,shift,axis=int(rng.integers(2))),t,(L,L))
    y=(xy@t[:,:2].T+t[:,2]+rng.normal(0,.15,xy.shape)).astype('f')
    scores=[]
    for image in (target,impostor):
        altered=(np.maximum(image,0)**rng.uniform(.80,1.20))*rng.uniform(.8,1.2)
        scores.append(spatial(one,(None,None,altered.astype('f'),target_mask),xy,y))
    return scores


def run():
    rows,_,mats=load()
    split=pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv')
    lizards=META[META.dataset.eq('TexasHornedLizards')].index
    work=[('salamander',i) for i in split.loc[split.role.ne('test'),'image_id']]+[('lizard',i) for i in lizards]
    with ProcessPoolExecutor(5) as pool:
        bank=dict(pool.map(describe,work,chunksize=8))
    lookup=pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    cv2.setNumThreads(1)
    cv2.setRNGSeed(70)
    records=[]
    for part,items in split[split.role.ne('test')].groupby('role'):
        ids=pd.Index(items.image_id)
        pos=rows.index.get_indexer(ids)
        view=rows.loc[ids].orientation.to_numpy()
        candidate=np.zeros((len(ids),len(ids)),bool)
        for matrix in (mats[0],mats[2]):
            sim=matrix[np.ix_(pos,pos)].copy()
            sim[view[:,None]!=view[None,:]]=-np.inf
            np.fill_diagonal(sim,-np.inf)
            # Use eight nearest per source, avoiding ties at zero for spot counts.
            near=np.argsort(-sim,axis=1,kind='stable')[:,:8]
            va=np.take_along_axis(sim,near,axis=1)
            np.put_along_axis(candidate,near,np.take_along_axis(candidate,near,axis=1)|(va>0),axis=1)
        left,right=np.where(np.triu(candidate|candidate.T,1))
        for a,b in zip(ids[left],ids[right],strict=True):
            records.append(dict(part=part,a=a,b=b,truth=rows.at[a,'identity']==rows.at[b,'identity'],
                                **real_pair(bank[a],bank[b])))
        print(part,len(left),flush=True)
    hsu=pd.read_csv(ROOT/'experiments/results/07_lizard_hsu_graph/pair_scores.csv')
    ids=pd.Index(lizards)
    candidate=np.zeros((len(ids),len(ids)),bool)
    a,b=ids.get_indexer(hsu.left),ids.get_indexer(hsu.right)
    assert min(a.min(),b.min())>=0
    for col in ('aliked_matches','sift_matches'):
        sim=np.zeros(candidate.shape)
        sim[a,b]=sim[b,a]=hsu[col]
        near=np.argsort(-sim,axis=1,kind='stable')[:,:10]
        np.put_along_axis(candidate,near,True,axis=1)
    base=lookup.loc[ids].to_numpy()
    keep=np.triu(candidate|candidate.T|(base[:,None]==base[None,:]),1)
    for left,right in zip(*np.where(keep),strict=True):
        i,j=ids[left],ids[right]
        records.append(dict(part='lizard',a=i,b=j,existing=base[left]==base[right],**real_pair(bank[i],bank[j])))
    rng=np.random.default_rng(70)
    for i in ids:
        for label,values in enumerate(synthetic(bank[i],rng)):
            records.append(dict(part='synthetic',a=i,b=i,truth=label==0,**values))
    pairs=pd.DataFrame(records)
    metrics=[]
    for variant,cols in [('geometry',GEO),('pigment',GEO+PATTERN)]:
        fit=pairs[pairs.part.eq('fit')]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500))
        model.fit(fit[cols],fit.truth.astype(int))
        pairs[variant]=model.predict_proba(pairs[cols])[:,1]
        cal=pairs[pairs.part.eq('cal')].sort_values(variant,ascending=False)
        positives=cal.truth.astype(int).cumsum()
        take=(positives/np.arange(1,len(cal)+1)>=.98)&(positives>=8)&(~cal[variant].duplicated(keep='last'))
        cut=cal.loc[take,variant].min() if take.any() else 1.01
        for role,g in pairs.groupby('part'):
            selected=g[variant].ge(cut)
            audit=dict(method=variant,part=role,cut=float(cut),pairs=len(g),accepted=int(selected.sum()))
            if role!='lizard':
                y=g.truth.astype(int)
                audit.update(ap=average_precision_score(y,g[variant]),auc=roc_auc_score(y,g[variant]),
                             true_accepted=int(y[selected].sum()),false_accepted=int((1-y[selected]).sum()))
            else:
                audit.update(existing=int((selected & g.existing.eq(True)).sum()),novel=int((selected & g.existing.eq(False)).sum()))
            metrics.append(audit)
        pairs[variant+'_accept']=pairs[variant]>=cut
    pairs.to_csv(DEST/'pairs.csv',index=False)
    res=pd.DataFrame(metrics)
    res.to_csv(DEST/'metrics.csv',index=False)
    print(res.to_string(index=False),flush=True)


if __name__=='__main__':
    run()
