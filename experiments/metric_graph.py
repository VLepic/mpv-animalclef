"""Gallery-trained within-identity metric and transductive query expansion."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from experiments import graphs
from experiments.dense_fusion import vectors
from experiments.fusion import OUT, OLD

DEST=OUT/'58_metric_graph'


def component_vectors(kind,ids,banks):
    result={name:normalize(np.stack([bank[i] for i in ids])) for name,bank in zip(('mega','miew','dino'),banks,strict=True)}
    index,dense=vectors(kind)
    pos=index.get_indexer(ids)
    assert (pos>=0).all()
    result.update({k:v[pos] for k,v in dense.items()})
    if kind=='lynx':
        for directory in ('lynx_finetune','lynx_strong_augmentation'):
            base=OLD/directory
            order=pd.Index(pd.read_csv(base/'frozen_rows.csv').image_id)
            loc=order.get_indexer(ids)
            assert (loc>=0).all()
            result[directory]=normalize(np.load(base/'evaluated_embeddings.npy')[loc])
    return result


def normalized_gram(k):
    scale=np.sqrt(np.maximum(np.diag(k),1.e-7))
    return np.clip(k/(scale[:,None]*scale[None,:]),-1,1)


def within_metric(k,labels,ridge):
    n=len(labels)
    # Rows of C subtract each gallery individual's empirical mean.
    _,code=np.unique(labels,return_inverse=True)
    c=np.eye(n)-(code[:,None]==code[None,:])/np.bincount(code)[code,None]
    centered=c@k[:n,:]
    inner=centered[:,:n]@c.T
    inner.flat[::n+1]+=ridge
    corrected=k-centered.T@cho_solve(cho_factor(inner,lower=True),centered)
    return normalized_gram(corrected)


def query_scores(k,n,labels,steps):
    # Work in kernel space. Expansion uses visual neighbours including gallery.
    rows=np.arange(len(k))
    sim=k.copy()
    np.fill_diagonal(sim,-np.inf)
    near=np.argpartition(sim,-8,axis=1)[:,-8:]
    score=np.take_along_axis(sim,near,axis=1)
    weights=np.exp((score-score.max(axis=1,keepdims=True))*18)
    weights/=weights.sum(axis=1,keepdims=True)
    for _ in range(steps):
        left=k.copy()
        for col in range(8):
            left+=weights[:,col,None]*k[near[:,col]]
        out=left.copy()
        for col in range(8):
            out+=left[:,near[:,col]]*weights[:,col]
        k=normalized_gram(out)
    query=k[n:,n:].copy()
    g=k[n:,:n]
    order=np.argsort(labels,kind='stable')
    starts=np.r_[0,np.flatnonzero(labels[order][1:]!=labels[order][:-1])+1]
    gal=np.maximum.reduceat(g[:,order],starts,axis=1)
    # Positive overlap with known identities, downweight unconfident assignments.
    scaled=np.exp((gal-gal.max(axis=1,keepdims=True))*20)
    post=normalize(scaled,norm='l1')
    support=np.sqrt(post)@np.sqrt(post).T
    return {'visual':query, 'gallery':.7*query+.3*support}


def methods(kind, ids, gal, banks):
    labels=graphs.META.loc[gal,'identity'].to_numpy()
    all_ids=np.r_[gal,ids]
    features=component_vectors(kind,all_ids,banks)
    names=list(features)
    base={'miew':[names.index('miew')], 'wildlife':[i for i,k in enumerate(names) if k in ('miew','dino','mega','lynx_finetune','lynx_strong_augmentation')], 'd3':[i for i,k in enumerate(names) if k.startswith(('cls','mean','vlad'))]}
    families={}
    for name,indices in base.items():
        grams=[]
        for i in indices:
            v=features[names[i]].astype(np.float32)
            v=normalize(v-v[:len(gal)].mean(axis=0))
            grams.append(v@v.T)
        families[name]=np.mean(grams,axis=0).astype(np.float64)
    families['ensemble']=.45*families['miew']+.25*families['wildlife']+.3*families['d3']
    for name,k in families.items():
        for ridge in (0.,.3,3.):
            mapped=within_metric(k,labels,ridge) if ridge else k
            for steps in (0,1,2):
                for key,query in query_scores(mapped,len(gal),labels,steps).items():
                    yield (name,ridge,steps,key), query


def main(kind):
    ev,cal,gal,banks=graphs.read(kind)
    labels=graphs.META.loc[cal,'identity'].to_numpy()
    assert set(labels).isdisjoint(graphs.META.loc[ev,'identity'])
    cuts=np.arange(.12,.95,.02)
    records=[]
    # Unsupervised graph hyperparameters use the complete identity-disjoint calibration query set.
    for (name,ridge,steps,key),sim in methods(kind,cal,gal,banks):
        dist=squareform(np.clip(1.-sim,0.,2.),checks=False)
        for link in ('average','single'):
            tree=linkage(dist,method=link)
            for cut in cuts:
                pred=fcluster(tree,1.-cut,criterion='distance')
                records.append((name,ridge,steps,key,link,cut,adjusted_rand_score(labels,pred)))
    table=pd.DataFrame(records,columns=['family','ridge','steps','source','link','cut','ari'])
    best=table.loc[table.ari.idxmax()].to_dict()
    variant=(best['family'],best['ridge'],best['steps'],best['source'])
    for params,sim in methods(kind,ev,gal,banks):
        if params==variant:
            tree=linkage(squareform(np.clip(1.-sim,0.,2.),checks=False),method=best['link'])
            pred=fcluster(tree,1.-best['cut'],criterion='distance')
            break
    truth=graphs.META.loc[ev,'identity'].to_numpy()
    metrics={'calibration':best,'holdout_ari':adjusted_rand_score(truth,pred),'clusters':len(set(pred))}
    DEST.mkdir(exist_ok=True)
    table.to_csv(DEST/f'{kind}_calibration.csv',index=False)
    pd.DataFrame(dict(image_id=ev,cluster=pred)).to_csv(DEST/f'{kind}_holdout.csv',index=False)
    (DEST/f'{kind}_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(kind,metrics,flush=True)

if __name__=='__main__':
    for kind in ('lynx','salamander'):
        main(kind)
