"""Estimate belly alignment on one end and score skin texture at the other."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd

from experiments.lizard_dense_belly import DEST,GRID,HEIGHT,ROLES,WIDTH

GEOMETRY = ['coarse','inliers','inlier_merit','coverage','median_error','geometry_margin']
TEXTURE = ['verified_ends','weak_correlation','weak_gap','mean_correlation','mean_gap']
DATA = {}


def registration(j,merit,where):
    use = np.flatnonzero(where & (merit>0))
    if len(use)<4:
        return None,None
    order = use[np.argsort(-merit[use],kind='stable')[:40]]
    first,second = GRID[order],GRID[j[order]]
    transform,mask = cv2.estimateAffinePartial2D(first,second,method=cv2.RANSAC,
        ransacReprojThreshold=10.,maxIters=300,confidence=.995,refineIters=5)
    if transform is None:
        return None,None
    linear = transform[:,0]
    if not .65<=np.linalg.norm(linear)<=1.55 or abs(np.arctan2(linear[1],linear[0]))>.60:
        return None,None
    accepted = order[mask.ravel().astype(bool)]
    if len(accepted)<4:
        return None,None
    return transform,accepted


def cross_texture(source,target,m1,m2,affine,bottom):
    # The nearest descriptor centre in the fitted half is at least 48 px away.
    rows = np.arange(140,HEIGHT-9,4) if bottom else np.arange(9,84,4)
    cols = np.arange(9,WIDTH-9,4)
    x,y = np.meshgrid(cols,rows)
    u = (affine[0,0]*x+affine[0,1]*y+affine[0,2]).astype('f')
    v = (affine[1,0]*x+affine[1,1]*y+affine[1,2]).astype('f')
    valid = m1[y,x].astype(bool) & ((v>=140) if bottom else (v<=83)) & (v>=6)&(v<HEIGHT-6)&(u>=6)&(u<WIDTH-6)
    valid &= cv2.remap(m2,u,v,cv2.INTER_NEAREST).astype(bool)
    if valid.sum()<100:
        return None
    original = source[y[valid],x[valid]]
    original = original-original.mean(axis=0)
    norm = np.linalg.norm(original,axis=0)
    if norm.min()<.01:
        return None
    scores = []
    for dx,dy in ((0,0),(5,0),(-5,0),(0,5),(0,-5)):
        warped = cv2.remap(target,u+dx,v+dy,cv2.INTER_LINEAR)[valid]
        warped -= warped.mean(axis=0)
        corr = (original*warped).sum(axis=0)/np.maximum(.0001,norm*np.linalg.norm(warped,axis=0))
        scores.append(float(corr.mean()))
    return scores[0],scores[0]-max(scores[1:])


def evidence(j,merit):
    affine,used = registration(j,merit,np.ones(len(GRID),bool))
    if affine is None:
        return [0,0.,0.,16.],0.
    p,q = GRID[used],GRID[j[used]]
    err = np.linalg.norm(p@affine[:,:2].T+affine[:,2]-q,axis=1)
    coverage = min(cv2.contourArea(cv2.convexHull(x)) for x in (p,q))/(WIDTH*HEIGHT)
    mass = float(merit[used].sum())
    return [len(used),mass,coverage,float(np.median(err))],mass*np.sqrt(coverage)


def verify(t):
    a,b = int(DATA['a'][t]),int(DATA['b'][t])
    loc,merit = DATA['matches'][t],DATA['merits'][t]
    pair = [evidence(loc[f],merit[f]) for f in range(2)]
    flip = int(pair[1][1]>pair[0][1] or (pair[1][1]==pair[0][1] and DATA['coarse'][t,1]>DATA['coarse'][t,0]))
    geom,score = pair[flip]
    j = loc[flip]
    out = []
    src,dst = DATA['images'][a],DATA['images'][b]
    m1,m2 = DATA['safe'][a],DATA['safe'][b]
    if flip:
        dst,m2 = np.ascontiguousarray(dst[::-1,::-1]),np.ascontiguousarray(m2[::-1,::-1])
    for bottom in (False,True):
        half = GRID[:,1]<=87.5 if bottom else GRID[:,1]>=135.5
        affine,_ = registration(j,merit[flip],half & half[j])
        if affine is None:
            continue
        measurements = [cross_texture(src,dst,m1,m2,affine,bottom),
                        cross_texture(dst,src,m2,m1,cv2.invertAffineTransform(affine),bottom)]
        if all(x is not None for x in measurements):
            out.append(np.min(measurements,axis=0))
    # Missing measurements have an explicit count, alongside neutral values.
    weak = np.min(out,axis=0) if out else [0.,0.]
    avg = np.mean(out,axis=0) if out else [0.,0.]
    return [DATA['ids'][a],DATA['ids'][b],flip,float(DATA['coarse'][t,flip]),*geom,
            score-pair[1-flip][1],len(out),*weak,*avg]


def run(role):
    with np.load(DEST/f'{role}_belly.npz') as f:
        DATA['ids'] = f['ids']
        DATA['images'] = np.ascontiguousarray(f['textures'].transpose(0,2,3,1),dtype='f')
        # A five-pixel erosion keeps all shifted controls on the animal.
        DATA['safe'] = np.array([cv2.erode(m,np.ones((13,13),'uint8'),
                                 borderType=cv2.BORDER_CONSTANT,borderValue=0) for m in f['masks']])
    with np.load(DEST/f'{role}_matches.npz') as f:
        DATA.update({k:f[k] for k in f.files})
    DATA['merits'] = DATA['merits'].astype('f')
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        rows = list(pool.map(verify,range(len(DATA['a'])),chunksize=24))
    result = pd.DataFrame(rows,columns=['a','b','flip',*GEOMETRY,*TEXTURE])
    result.to_csv(DEST/f'{role}_registration.csv.gz',index=False)
    print(role,len(result),'verified ends',result.verified_ends.value_counts().to_dict(),flush=True)
    DATA.clear()


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(126)
    for role in ROLES:
        run(role)
