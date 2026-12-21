"""Measure independent spatial support among population-normalised lizard votes."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd

from experiments.lizard_population_spots import DEST,ROLES

VOTES = ['separate','total_weight','top_weight','two_directions','weaker_direction']
GEOM = ['inliers','inlier_weight','inlier_ratio','spread','two_sided_inliers','residual']
DATA = {}


def independent_votes(pair):
    start,end = DATA['offsets'][pair:pair+2]
    if start==end:
        return None
    a,b = DATA['pairs'][pair]
    index = DATA['indices'][start:end]
    w = DATA['weights'][start:end]
    xy = DATA['xy']
    p,q = xy[a,index[:,0]],xy[b,index[:,1]]
    forward = index[:,2].astype(bool)
    # Merge repeated votes from simulated views and both search directions
    # before fitting the transform. Never count either body location twice.
    used = np.zeros(len(w),bool)
    chosen = []
    two_sides = []
    for k in np.argsort(-w,kind='stable'):
        if used[k]:
            continue
        dl = np.square(p-p[k]).sum(axis=1)<=7**2
        dr = np.square(q-q[k]).sum(axis=1)<=7**2
        same = dl & dr
        two_sides.append(forward[same].any() and (~forward[same]).any())
        chosen.append(k)
        used |= dl | dr
        if len(chosen)==80:
            break
    k = np.array(chosen,int)
    both = np.array(two_sides,bool)
    return p[k],q[k],w[k],both,min(w[forward].sum(),w[~forward].sum())


def pair_stats(pair):
    support = independent_votes(pair)
    if support is None:
        return [0.]*10+[16.]
    x,y,w,both,weaker = support
    votes = [len(w),w.sum(),w.max(),both.sum(),weaker]
    missing = [0.,0.,0.,0.,0.,16.]
    if len(w)<4:
        return votes+missing
    transform,mask = cv2.estimateAffine2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=7.,
                                         maxIters=500,confidence=.995,refineIters=8)
    if transform is None:
        return votes+missing
    linear = transform[:,:2]
    scales = np.linalg.svd(linear,compute_uv=False)
    if np.linalg.det(linear)<=0 or min(scales)<.4 or max(scales)>2.6 or scales[0]/scales[1]>2.5:
        return votes+missing
    # Re-check all independently supported correspondences after refinement.
    err = np.linalg.norm(x@linear.T+transform[:,2]-y,axis=1)
    keep = err<=7.
    if keep.sum()<4:
        return votes+missing
    spread = min(cv2.contourArea(cv2.convexHull(s[keep])) for s in (x,y))/512**2
    return votes+[keep.sum(),w[keep].sum(),keep.mean(),spread,both[keep].sum(),np.median(err[keep])]


def load_votes(role,source=DEST):
    with np.load(source/f'{role}_spots.npz') as f:
        ids = f['ids']
        DATA['xy'] = f['xy']
    with np.load(source/f'{role}_votes.npz') as f:
        x = f['index']
        weights = f['weight'].astype('f')
    n = len(ids)
    forward = x[:,0]<x[:,1]
    a = np.minimum(x[:,0],x[:,1]).astype('int64')
    b = np.maximum(x[:,0],x[:,1])
    ix = n*a-a*(a+1)//2+(b-a-1)
    order = np.argsort(ix,kind='stable')
    pairs = np.column_stack(np.triu_indices(n,1))
    DATA['indices'] = np.stack([np.where(forward,x[:,2],x[:,3]),np.where(forward,x[:,3],x[:,2]),forward],axis=1)[order]
    DATA['weights'] = weights[order]
    DATA['offsets'] = np.searchsorted(ix[order],np.arange(len(pairs)+1))
    DATA['pairs'] = pairs
    assert np.array_equal(pairs[ix],np.column_stack([a,b]))
    return ids,pairs


def run(role,destination=DEST):
    ids,pairs = load_votes(role,destination)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        values = list(pool.map(pair_stats,range(len(pairs)),chunksize=96))
    d = pd.DataFrame(values,columns=[*VOTES,*GEOM])
    d.insert(0,'b',ids[pairs[:,1]])
    d.insert(0,'a',ids[pairs[:,0]])
    d.to_csv(destination/f'{role}_pairs.csv.gz',index=False)
    print(role,'all',len(d),'with four inliers',d.inliers.ge(4).sum(),flush=True)
    DATA.clear()


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(127)
    for r in ROLES:
        run(r)
