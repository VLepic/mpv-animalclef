"""Find Hessian-Affine regions and compare population-normalized RootSIFT correspondences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd

from experiments import lizard_population_geometry as geometry
from experiments.graphs import OUT
from experiments.lizard_dense_belly import ROLES as ORIGINAL, raw_image, sources
from experiments.lizard_new_recaptures import DEST as FRESH, NEW

DEST = OUT/'178_lizard_hessian_affine'
ROLES = (*ORIGINAL, *NEW)
CAP = 384


def rows(role):
    if role in NEW:
        meta = pd.read_csv(FRESH/'photos.csv',dtype=str).set_index('image_id')
        base = pd.read_csv(FRESH/f'{role}_predictions.csv',dtype=str).set_index('image_id').before
        return meta[meta.role.eq(role)].join(base.rename('hsu'))
    return sources(role)


def extract(key, role):
    import pyhesaff
    rgb,mask = raw_image(key,role)
    gray = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    k,desc = pyhesaff.detect_feats_in_image(gray, rotation_invariance=True, affine_invariance=True)
    dist = cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    if not len(k):
        return k,desc,len(k)
    x,y = np.clip(np.rint(k[:,:2]).astype(int),0,511).T
    triangle = np.stack((k[:,2],np.zeros(len(k)),k[:,3],k[:,4]),axis=1).reshape(-1,2,2)
    radius = np.linalg.svd(triangle,compute_uv=False)[:,0]
    eligible = np.flatnonzero(dist[y,x]>=np.maximum(6.,radius))
    sigmas = np.array([1.6,2.4,3.8,6.,9.])
    scale = np.sqrt(np.abs(k[:,2]*k[:,4]))/5.1961524227
    level = np.abs(np.log(np.maximum(scale[:,None],1.e-6)/sigmas)).argmin(axis=1)
    strength = np.zeros(len(k))
    for j,sigma in enumerate(sigmas):
        take = eligible[level[eligible]==j]
        if len(take):
            sm = cv2.GaussianBlur(gray.astype('f'),(0,0),sigma)
            xx,xy,yy = [cv2.Sobel(sm,cv2.CV_32F,dx,dy,ksize=3)[y[take],x[take]] for dx,dy in [(2,0),(1,1),(0,2)]]
            strength[take] = sigma**4*(xx*yy-xy**2)
    taken,limits,positions = [],{},set()
    for i in eligible[np.argsort(-strength[eligible],kind='stable')]:
        loc = (int(round(k[i,0]/3)),int(round(k[i,1]/3)))
        cell = x[i]//32,y[i]//32
        if loc in positions or limits.get(cell,0)>=8:
            continue
        limits[cell] = limits.get(cell,0)+1
        positions.add(loc)
        taken.append(i)
        if len(taken)==CAP:
            break
    return k[taken],desc[taken],len(k)


def features(role):
    ids=rows(role).index
    xy=np.zeros((len(ids),CAP,2),'f')
    vec=np.zeros((len(ids),CAP,128),'uint8')
    counts,raw=[],[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as workers:
        for i,(k,d,total) in enumerate(workers.map(extract,ids,repeat(role),chunksize=2)):
            n=len(k)
            xy[i,:n]=k[:,:2]
            vec[i,:n]=d
            counts.append(n)
            raw.append(total)
    np.savez(DEST/f'{role}_spots.npz',ids=ids.to_numpy(dtype=str),xy=xy,vec=vec,n=counts)
    pd.DataFrame(dict(image_id=ids,raw=raw,selected=counts)).to_csv(DEST/f'{role}_coverage.csv',index=False)
    print(role,'features',len(ids),sum(counts),min(counts),int(np.median(counts)),max(counts),flush=True)


def first_six(index, vectors, owner, queries):
    out=[]
    values=[]
    distances, neighbours=index.search(vectors[queries],64)
    for k,j in enumerate(queries):
        ranked=neighbours[k]
        seen={owner[j]}
        positions=[]
        for rank,ind in enumerate(ranked):
            if ind>=0 and owner[ind] not in seen:
                positions.append(rank)
                seen.add(owner[ind])
                if len(positions)==6:
                    break
        if len(positions)==6:
            out.append(ranked[positions])
            values.append(distances[k,positions])
            continue
        # A dense repeated pattern can fill the original 64 hits from a single photograph.
        query_scores=vectors @ vectors[j]
        valid,starts=np.unique(owner,return_index=True)
        per_image=np.maximum.reduceat(query_scores,starts)
        per_image[valid==owner[j]]=-np.inf
        best=np.argsort(-per_image)[:6]
        ends=np.r_[starts[1:],len(owner)]
        chosen=[starts[i]+query_scores[starts[i]:ends[i]].argmax() for i in best]
        out.append(chosen)
        values.append(per_image[best])
    return np.array(out),np.array(values)


def votes(role):
    import faiss
    faiss.omp_set_num_threads(4)
    with np.load(DEST/f'{role}_spots.npz') as data:
        counts=data['n']
        d=data['vec']
    owner,local=np.where(np.arange(CAP)[None,:]<counts[:,None])
    all_vec=d[owner,local].astype('f')
    vectors=np.sqrt(all_vec/np.maximum(all_vec.sum(axis=1,keepdims=True),1))
    del all_vec,d
    ids=np.arange(len(vectors))
    rng=np.random.default_rng(178+ROLES.index(role))
    queries=rng.choice(ids,128,replace=False)
    # Exact scores for the audit are reduced separately over the descriptors of every other photo.
    scores=vectors[queries]@vectors.T
    valid=np.flatnonzero(counts)
    starts=np.r_[0,np.cumsum(counts)][valid]
    exact=np.maximum.reduceat(scores,starts,axis=1)
    exact[owner[queries,None]==valid[None,:]]=-np.inf
    rank=np.argsort(-exact,axis=1)[:,:6]
    truth_top=valid[rank[:,0]]
    truth_sixth=exact[np.arange(len(queries)),rank[:,5]]
    index=faiss.IndexIVFFlat(faiss.IndexFlatIP(128),128,512,faiss.METRIC_INNER_PRODUCT)
    index.cp.seed=178
    index.cp.niter=15
    index.train(vectors[rng.choice(ids,min(len(ids),40000),replace=False)])
    index.add(vectors)
    audits=[]
    for probe in (32,64,128,512):
        index.nprobe=probe
        choice,sim=first_six(index,vectors,owner,queries)
        correct=owner[choice[:,0]]==truth_top
        difference=np.abs(sim[:,5]-truth_sixth)
        audits.extend(dict(probe=probe,query=int(q),top_equal=bool(c),sixth_error=float(err)) for q,c,err in zip(queries,correct,difference))
        if correct.mean()>=.97 and (difference<=.01).mean()>=.95:
            break
    else:
        raise AssertionError('Neighbour search failed to reproduce the exact reference')
    pd.DataFrame(audits).to_csv(DEST/f'{role}_index_audit.csv',index=False)
    edges,weights=[],[]
    for start in range(0,len(ids),512):
        q=ids[start:start+512]
        best,sim=first_six(index,vectors,owner,q)
        weight=np.log(np.maximum(1.-sim[:,5:],1e-5)/np.maximum(1.-sim[:,:5],1.e-5)).clip(min=0)
        dst=best[:,:5]
        pairs=np.stack([np.broadcast_to(owner[q,None],dst.shape),owner[dst],np.broadcast_to(local[q,None],dst.shape),local[dst]],axis=2)
        edges.append(pairs[weight>0].astype('uint16'))
        weights.append(weight[weight>0].astype('float16'))
    ix,w=np.concatenate(edges),np.concatenate(weights)
    keep=w>0
    np.savez_compressed(DEST/f'{role}_votes.npz',index=ix[keep],weight=w[keep])
    print(role,'votes',int(keep.sum()),'search probes',index.nprobe,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['features','votes','geometry'])
    parser.add_argument('roles',nargs='*',choices=ROLES)
    options=parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(127)
    for role in options.roles or ROLES:
        if options.stage=='geometry':
            geometry.run(role,DEST)
        else:
            {'features':features,'votes':votes}[options.stage](role)
