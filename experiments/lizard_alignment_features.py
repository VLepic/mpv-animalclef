"""Measure population matches distant from an independent LightGlue registration."""
import cv2
import numpy as np
import pandas as pd

from experiments.hsu_lizard_matching import OUTPUT
from experiments import lizard_population_geometry as population
from experiments.lizard_alignment_candidates import DEST,POP,shortlist
from experiments.lizard_dense_belly import ROLES,PANELS
from experiments.lizard_recapture_evaluate import masks_for

LOCAL = ['count','inside','inliers','spread']
CROSS = ['extra','weight','both','coverage','error']


def spread(p,q):
    if len(p)<3:
        return 0.
    return min(cv2.contourArea(cv2.convexHull(x)) for x in (p,q))/512**2


def registration(p,q):
    if len(p)<4:
        return None,None
    affine,mask = cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=7.,maxIters=1000,confidence=.995)
    if affine is None or not .45<=np.linalg.norm(affine[:,0])<=2.2:
        return None,None
    ix = np.flatnonzero(mask.ravel())
    if len(ix)<4:
        return None,None
    return affine,ix


def measure_pair(p,q,pop):
    missing = [0,0.,0,0.,16.]
    affine,ix = registration(p,q)
    if affine is None:
        return [len(p),0,0.,*missing]
    geom = [len(p),len(ix),spread(p[ix],q[ix])]
    if pop is None:
        return geom+missing
    # Retain up to 12 well-separated landmarks. Refit on exactly these and
    # exclude their neighbourhoods on both images from validation.
    sel = [int(ix[np.argmin(np.square(p[ix]-p[ix].mean(axis=0)).sum(axis=1))])]
    dist = np.full(len(ix),np.inf)
    while len(sel)<min(12,len(ix)):
        delta = np.minimum(np.square(p[ix]-p[sel[-1]]).sum(axis=1),np.square(q[ix]-q[sel[-1]]).sum(axis=1))
        dist = np.minimum(dist,delta)
        best = dist.argmax()
        if dist[best]<9**2:
            break
        sel.append(int(ix[best]))
    affine,fit = registration(p[sel],q[sel])
    if affine is None:
        return geom+missing
    f = np.asarray(sel)[fit]
    x,y,weight,both,_ = pop
    safe = (np.square(x[:,None]-p[f]).sum(axis=2).min(axis=1)>=18**2)
    safe &= np.square(y[:,None]-q[f]).sum(axis=2).min(axis=1)>=18**2
    err = np.linalg.norm(x@affine[:,:2].T+affine[:,2]-y,axis=1)
    # Symmetric reprojection error in the original 512 px frame.
    scale = np.linalg.norm(affine[:,0])
    err = np.maximum(err,err/scale)
    ok = safe & (err<=8.)
    if not ok.any():
        return geom+missing
    return geom+[int(ok.sum()),float(weight[ok].sum()),int(both[ok].sum()),spread(x[ok],y[ok]),float(np.median(err[ok]))]


def run(role,*,population_folder=POP,match_folder=None,destination=DEST):
    ids,all_pairs = population.load_votes(role,population_folder)
    d,pairs = shortlist(role,population_folder,pd.Index(ids))
    indices = d.index.to_numpy()
    assert np.array_equal(all_pairs[indices],pairs)
    support = [population.independent_votes(ix) for ix in indices]
    # Check the refactored population scorer against the saved pre-refactor run.
    sample = np.linspace(0,len(indices)-1,32,dtype=int)
    replay = np.array([population.pair_stats(indices[i]) for i in sample])
    np.testing.assert_allclose(replay,d.iloc[sample][population.VOTES+population.GEOM],rtol=1.e-5,atol=1.e-6)
    population.DATA.clear()
    mask = masks_for(role,ids)
    for name in ('aliked','sift'):
        folder = match_folder or (DEST/'fit' if role=='fit' else OUTPUT if role=='test' else PANELS/role)
        with np.load(folder/f'{name}_matches.npz') as data:
            assert np.array_equal(ids,data['image_ids'])
            edges,pts,triples,counts = (data[key] for key in ('pairs','keypoints','matches','counts'))
            offsets = np.searchsorted(triples[:,0],np.arange(len(edges)+1))
        if role=='fit':
            assert np.array_equal(edges,pairs)
            use = np.arange(len(edges))
        else:
            assert np.array_equal(edges[indices],pairs)
            use = indices
        inside = np.zeros(pts.shape[:2],bool)
        for i,(inner,_) in enumerate(mask):
            u,v = np.clip(np.rint(pts[i]).astype(int),0,511).T
            inside[i] = inner[v,u]>0
        values = []
        for t,k in enumerate(use):
            a,b = edges[k]
            i,j = triples[offsets[k]:offsets[k+1],1:].T
            keep = inside[a,i]&inside[b,j]
            values.append([counts[k],*measure_pair(pts[a,i[keep]],pts[b,j[keep]],support[t])])
        for col,val in zip(LOCAL+CROSS,np.array(values).T,strict=True):
            d[f'{name}_{col}'] = val
    d['two_extra'] = d[['aliked_extra','sift_extra']].max(axis=1).ge(2)
    d.to_csv(destination/f'{role}_pairs.csv.gz',index=False)
    print(role,'shortlist',len(d),'two independent confirmations',d.two_extra.sum(),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(129)
    for role in ROLES:
        run(role)
