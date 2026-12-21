"""Measure off-landmark rank texture on an independent LightGlue registration."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd

from experiments.hsu_lizard_matching import OUTPUT
from experiments.lizard_alignment_candidates import shortlist,DEST as PRIOR,POP
from experiments.lizard_alignment_features import registration
from experiments.lizard_dense_belly import OUT,PANELS,ROLES,raw_image,sources
from experiments.lizard_new_recaptures import DEST as FRESH,NEW
from experiments.lizard_recapture_evaluate import masks_for

DEST = OUT/'132_lizard_registered_belly_texture'
FIELDS = ['sites','contrasts','weak_agreement','weak_advantage','mean_agreement','mean_advantage']


def library():
    src = DEST/'rank_texture.cpp'
    target = Path('/tmp')/('animalclef_ranktexture_'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not target.exists():
        temp = target.with_suffix('.tmp.so')
        subprocess.run(['c++','-O3','-Wall','-Werror','-std=c++17','-shared','-fPIC',str(src),'-o',str(temp)],check=True)
        temp.replace(target)
    ptr = np.ctypeslib.ndpointer
    fn = ctypes.CDLL(str(target)).evaluate
    fn.argtypes = [ptr(np.uint8,flags='C')]*4+[ptr(np.float32,flags='C')]*3+[ctypes.c_int,ptr(np.float32,flags='C')]
    fn.restype = None
    return fn


def photos(role,ids):
    output = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    for k in ids:
        rgb,alpha = raw_image(k,role)
        gray = cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(256,256),interpolation=cv2.INTER_AREA)
        signal = cv2.GaussianBlur(gray,(0,0),.9)
        m = cv2.resize(alpha.astype('f'),(256,256),interpolation=cv2.INTER_AREA)
        safe = cv2.erode((m>.995).astype('uint8'),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        output.append((signal,safe))
    return output


def landmarks(p,q):
    mx,ix = registration(p,q)
    if mx is None:
        return None
    selected = [ix[np.argmin(np.square(p[ix]-p[ix].mean(axis=0)).sum(axis=1))]]
    distances = np.full(len(ix),np.inf)
    while len(selected)<min(12,len(ix)):
        u = selected[-1]
        dist = np.minimum(np.square(p[ix]-p[u]).sum(axis=1),np.square(q[ix]-q[u]).sum(axis=1))
        distances = np.minimum(distances,dist)
        b = distances.argmax()
        if distances[b]<9**2:
            break
        selected.append(ix[b])
    a,good = registration(p[selected],q[selected])
    if a is None:
        return None
    used = np.asarray(selected)[good]
    return a,p[used],q[used]


def directions(fn,one,two,transform,first,second):
    # A pixel centre in the 512 crop maps to (x+.5)/2-.5 in the 256 crop.
    m = transform.astype('f')
    m[:,2] = m[:,2]*.5+(m[:,:2]@np.full(2,.25,'f'))-.25
    p,q = (first+.5)*.5-.5,(second+.5)*.5-.5
    results = []
    for src,dst,mat,x,y in [(one,two,m,p,q),(two,one,cv2.invertAffineTransform(m),q,p)]:
        out = np.zeros(4,'f')
        fn(src[0],dst[0],src[1],dst[1],np.ascontiguousarray(mat,'f'),
           np.ascontiguousarray(x,'f'),np.ascontiguousarray(y,'f'),len(x),out)
        results.append(out)
    low = np.min(results,axis=0)
    return [*low,*np.mean(results,axis=0)[2:]]


def run(role,*,fresh_source=None,destination=DEST):
    if fresh_source is None and role in NEW:
        fresh_source = FRESH
    if fresh_source is not None:
        layout = pd.read_csv(fresh_source/'photos.csv')
        ids = pd.Index(layout.loc[layout.role.eq(role),'image_id'])
    else:
        ids = sources(role).index
    previous = fresh_source if fresh_source is not None else PRIOR
    frame = pd.read_csv(previous/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
    d,pairs = shortlist(role,fresh_source/'population' if fresh_source is not None else POP,ids)
    assert np.array_equal(frame[['a','b']],d[['a','b']].to_numpy())
    # Choose the detector by geometry only, before reading any off-landmark pixels.
    def strength(det):
        return np.log1p(frame[det+'_inliers'])*np.sqrt(frame[det+'_spread'])
    best = np.where(strength('sift')>strength('aliked'),'sift','aliked')
    frame['chosen_detector'] = best
    body = masks_for(role,ids)
    prepared = photos(role,ids)
    fn = library()
    result = np.zeros((len(frame),len(FIELDS)),'f')
    for det in ('aliked','sift'):
        folder = fresh_source/role if fresh_source is not None else PRIOR/'fit' if role=='fit' else OUTPUT if role=='test' else PANELS/role
        with np.load(folder/f'{det}_matches.npz') as data:
            edges,pts,triples = (data[key] for key in ('pairs','keypoints','matches'))
            assert np.array_equal(data['image_ids'],ids)
        index = d.index.to_numpy() if role!='fit' else np.arange(len(d))
        assert np.array_equal(edges[index],pairs)
        inside = np.array([m[0][np.clip(np.rint(v[:,1]).astype(int),0,511),np.clip(np.rint(v[:,0]).astype(int),0,511)]>0
                           for m,v in zip(body,pts,strict=True)])
        offsets = np.searchsorted(triples[:,0],np.arange(len(edges)+1))
        for t in np.flatnonzero((best==det)&frame[det+'_inliers'].ge(4)):
            k = index[t]
            a,b = edges[k]
            i,j = triples[offsets[k]:offsets[k+1],1:].T
            safe = inside[a,i]&inside[b,j]
            aligned = landmarks(pts[a,i[safe]],pts[b,j[safe]])
            if aligned is not None:
                result[t] = directions(fn,prepared[a],prepared[b],*aligned)
    for k,name in enumerate(FIELDS):
        frame[name] = result[:,k]
    frame['usable_texture'] = frame.sites.ge(30)&frame.contrasts.ge(100)
    frame.to_csv(destination/f'{role}_pairs.csv.gz',index=False)
    print(role,'measurable texture',int(frame.usable_texture.sum()),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('roles',nargs='+',choices=(*ROLES,*NEW))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(129)
    for r in parser.parse_args().roles:
        run(r)
