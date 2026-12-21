"""Measure ratio-tested reciprocal Hessian-Affine descriptors within a proposed pair."""
import json

import cv2
import numpy as np
import pandas as pd

from experiments.graphs import OUT
from experiments.lizard_hessian_affine import DEST, NEW
from experiments.lizard_hessian_affine_eval import score_info
from experiments.lizard_longitudinal_registration import data, proposals, ROLES


def match(v):
    rank=np.argsort(-v,axis=1)[:,:2]
    two=np.take_along_axis(v,rank,axis=1)
    return rank[:,0],np.sqrt(np.maximum(1.-two[:,0],1e-8)/np.maximum(1.-two[:,1],1e-8))


def geometry(p,q,scores):
    state=dict(mutual=len(p),separate=0,inliers=0,spread=0.,passed=False)
    accept=[]
    for i in np.argsort(scores,kind='stable'):
        if not accept or (np.linalg.norm(p[accept]-p[i],axis=1).min()>=8 and np.linalg.norm(q[accept]-q[i],axis=1).min()>=8):
            accept.append(i)
    p,q=p[accept],q[accept]
    state['separate']=len(p)
    if len(p)<4:
        return state
    mat,_=cv2.estimateAffine2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=7.,maxIters=500,confidence=.995,refineIters=8)
    if mat is None:
        return state
    s=np.linalg.svd(mat[:,:2],compute_uv=False)
    if np.linalg.det(mat[:,:2])<=0 or s.min()<.4 or s.max()>2.6 or s[0]/s[1]>2.5:
        return state
    inv=cv2.invertAffineTransform(mat)
    err_f=np.linalg.norm(p@mat[:,:2].T+mat[:,2]-q,axis=1)
    err_b=np.linalg.norm(q@inv[:,:2].T+inv[:,2]-p,axis=1)
    keep=np.maximum(err_f,err_b)<=7.
    n=int(keep.sum())
    area=min(cv2.contourArea(cv2.convexHull(z[keep])) for z in (p,q))/512**2 if n>=3 else 0.
    state.update(inliers=n,spread=area,passed=bool(n>=6 and area>=.003))
    return state


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(178)
    rng=np.random.default_rng(178)
    original=rng.uniform(size=(24,128)).astype('f')
    original/=np.linalg.norm(original,axis=1,keepdims=True)
    order=rng.permutation(len(original))
    found,ratio=match(original@original[order].T)
    assert np.array_equal(order[found],np.arange(len(order))) and ratio.max()<.01
    rows,results,accepted=[],[],[]
    prior=pd.read_csv(OUT/'174_lizard_longitudinal_registration/detector_checks.csv',dtype={'a':str,'b':str})
    for role in ROLES:
        base,prior_labels,rare,true=data(role)
        options={k:proposals(base,v) for k,v in prior_labels.items()}
        chosen=set(pair for groups in options.values() for _,edges in groups for pair in edges)
        before=prior[prior.role==role].groupby(['a','b']).passed.any()
        with np.load(DEST/f'{role}_spots.npz') as f:
            ids=pd.Index(f['ids'])
            assert ids.equals(base.index)
            coords=f['xy'];counts=f['n'];raw=f['vec'].astype('f')
        vectors=np.sqrt(raw/np.maximum(raw.sum(axis=-1,keepdims=True),1))
        confirmed={}
        for a,b in sorted(chosen):
            i,j=ids.get_loc(a),ids.get_loc(b)
            nu,nv=counts[i],counts[j]
            sim=vectors[i,:nu]@vectors[j,:nv].T
            f,rf=match(sim);g,rg=match(sim.T)
            loc=np.flatnonzero((g[f]==np.arange(nu))&(rf<=.8)&(rg[f]<=.8))
            report=geometry(coords[i,loc],coords[j,f[loc]],np.maximum(rf[loc],rg[f[loc]]))
            rows.append(dict(role=role,a=a,b=b,prior174=bool(before.at[(a,b)]),**report,
                             correct=None if true is None else true.at[a]==true.at[b],rare92=rare.at[a]==rare.at[b]))
            confirmed[a,b]=report['passed']
        for name,groups in options.items():
            est=base.copy()
            for group,edges in groups:
                if all(confirmed[edge] for edge in edges):
                    est.loc[base.isin(group)]=group[0]
                    for a,b in edges:
                        accepted.append(dict(role=role,method=name,a=a,b=b,correct=None if true is None else true.at[a]==true.at[b],
                                             identity=true.at[a] if true is not None and true.at[a]==true.at[b] else None,
                                             rare92=rare.at[a]==rare.at[b],prior174=bool(before.at[(a,b)])))
            meta=pd.DataFrame(index=base.index)
            if true is not None:
                meta['identity']=true
            info=score_info(role,meta,base,est)
            results.append(dict(role=role,method=name,**info))
    detail=pd.DataFrame(accepted,columns=['role','method','a','b','correct','identity','rare92','prior174'])
    pd.DataFrame(results).to_csv(DEST/'direct_evaluation.csv',index=False)
    pd.DataFrame(rows).to_csv(DEST/'direct_pair_checks.csv',index=False)
    detail.to_csv(DEST/'direct_accepted_pairs.csv',index=False)
    decision={}
    for name in ('combined','rank_texture'):
        sub=detail[detail.method==name]
        held=sub[sub.role.isin(['holdout',*NEW])]
        test=sub[(sub.role=='test')&sub.rare92.eq(False)]
        good=int(held.correct.eq(True).sum())
        animals=int(held.identity.nunique())
        fresh=int(held[held.role.isin(NEW)].correct.eq(True).sum())
        decision[name]=dict(held_pairs=len(held),correct=good,animals=animals,novel_test=len(test),fresh_correct=fresh,
                            supported=bool(len(test) and len(held) and good/len(held)>=.95 and animals>=3 and fresh))
    (DEST/'direct_decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(pd.DataFrame(results)[['role','method','added','good','delta']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
