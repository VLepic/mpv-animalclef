"""Shortlist pairs and verify facial-scale arrangements on held-out regions."""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.graphs import OUT
from experiments.turtle_scute_data import DEST, OLD, sources
from experiments.turtle_scute_regions import TRIANGLES, WIDTH, regions, triangles

EVIDENCE = ['extra_regions','fraction','spread','position_agreement','area_agreement','shape_agreement']


def matcher():
    with tempfile.TemporaryDirectory(prefix='animalclef_scute122_') as tmp:
        lib = Path(tmp)/'matcher.so'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC','-fopenmp',
                        str(DEST/'scute_match.cpp'),'-o',str(lib)],check=True)
        func = ctypes.CDLL(str(lib)).match_pairs
        ip = ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        fp = ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        func.argtypes = [ctypes.c_int]*3+[ip,ip,fp,ip,fp,fp]
        func.restype = None
    return func


def verify(func,pairs,bundle):
    p,t,s,n = bundle
    pairs = np.ascontiguousarray(pairs,dtype=np.int32)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or (len(pairs) and (pairs.min()<0 or pairs.max()>=len(n))):
        raise ValueError('Invalid photo indices')
    assert len(p)==len(t)==len(s)==len(n) and p.shape[1:]==(WIDTH,5)
    assert t.shape[1:]==(TRIANGLES,3) and s.shape[1:]==(TRIANGLES,4) and n.shape[1]==2
    out = np.zeros((len(pairs),len(EVIDENCE)),np.float32)
    func(len(pairs),WIDTH,TRIANGLES,pairs,n,p,t,s,out)
    assert np.isfinite(out).all() and (out>=-1.e-6).all()
    return out


def synthetic(func,ids,fit,bundle):
    p,t,s,n = bundle
    ix = ids.get_indexer(fit)
    choices = ix[n[ix,0]>=8]
    chosen = np.random.default_rng(122).choice(choices,min(len(choices),40),replace=False)
    points,tri,sign,counts = [np.repeat(x[chosen],3,axis=0) for x in bundle]
    rng = np.random.default_rng(1221)
    for j,key in enumerate(ids[chosen]):
        base = 3*j
        with np.load(OLD/f'{key}.npz') as raw:
            rgb,mask = raw['color'],raw['mask']
        h,w = mask.shape
        matrix = cv2.getRotationMatrix2D((w/2,h/2),8,.88)
        rotated = cv2.warpAffine(rgb,matrix,(w,h))
        rotated_mask = cv2.warpAffine(mask.astype('uint8'),matrix,(w,h),flags=cv2.INTER_NEAREST)>0
        q = regions(rotated,rotated_mask)
        scrambled = p[chosen[j],:n[chosen[j],0]].copy()
        scrambled[:,:2] = scrambled[rng.permutation(len(scrambled)),:2]
        for offset,arr in enumerate((q,scrambled),1):
            ii,ss = triangles(arr)
            at = base+offset
            counts[at] = [len(arr),len(ii)]
            points[at,:len(arr)] = arr
            if ii:
                tri[at,:len(ii)],sign[at,:len(ii)] = ii,ss
    data = points,tri,sign,counts
    results = []
    starts = np.arange(0,len(counts),3)
    for name,offset in [('self',0),('warped_pixels',1),('shuffled_region_shapes',2)]:
        matches = verify(func,np.column_stack([starts,starts+offset]),data)
        frame = pd.DataFrame(matches,columns=EVIDENCE)
        results.append(frame.assign(image_id=ids[chosen],case=name,original_regions=counts[starts,0],
                                    compared_regions=counts[starts+offset,0]))
    pd.concat(results).to_csv(DEST/'synthetic.csv',index=False)


def retrieval(ids,keys,vectors):
    pos = ids.get_indexer(keys)
    assert pos.min()>=0 and len(set(pos))==len(pos)
    out = set()
    for name,bank in vectors.items():
        active = np.ones(len(keys),bool) if name!='hist' else np.any(bank[pos]!=0,axis=1)
        sub = pos[active]
        if len(sub)<2:
            continue
        sim = bank[sub]@bank[sub].T
        np.fill_diagonal(sim,-np.inf)
        near = np.argsort(-sim,axis=1,kind='stable')[:,:min(12,len(sub)-1)]
        for a,b in zip(np.repeat(sub,near.shape[1]),sub[near].ravel(),strict=True):
            out.add((min(a,b),max(a,b)))
    return sorted(out)


def main():
    _,panels = sources()
    with np.load(DEST/'regions.npz') as data:
        ids = pd.Index(data['ids'])
        bundle = tuple(np.ascontiguousarray(data[k]) for k in ('points','triangles','signatures','counts'))
        vectors = {'hist':data['hist']}
    for name,path,field in [('miew',OUT/'62_reference_gallery/turtle/miew.npz','vectors'),
                            ('lora',OUT/'60_species_lora/turtle/vectors.npz','adapted')]:
        with np.load(path) as data:
            ix = pd.Index(data['image_id'].astype(int)).get_indexer(ids)
            assert ix.min()>=0
            vectors[name] = normalize(data[field][ix])
    func = matcher()
    synthetic(func,ids,panels['fit'].index,bundle)
    tasks = {k:retrieval(ids,v.index,vectors) for k,v in panels.items()}
    all_pairs = sorted(set.union(*(set(x) for x in tasks.values())))
    flat = np.array(all_pairs,dtype=np.int32)
    result = pd.DataFrame(verify(func,flat,bundle),columns=EVIDENCE)
    result['a'],result['b'] = ids[flat[:,0]],ids[flat[:,1]]
    for name,v in vectors.items():
        values = np.empty(len(flat),np.float32)
        for i in range(0,len(flat),1024):
            a,b = flat[i:i+1024].T
            values[i:i+len(a)] = np.einsum('ij,ij->i',v[a],v[b])
        result[name] = values
    which = {pair:i for i,pair in enumerate(all_pairs)}
    for role,edges in tasks.items():
        result.iloc[[which[e] for e in edges]].to_csv(DEST/f'{role}_pairs.csv.gz',index=False)
    print('Compared',len(flat),'different pairs',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
