"""Audit genuine HSU graph bridges using complete, independently learned cross-cut support."""
import json
from itertools import product

import cv2
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_lizard_matching import OUTPUT
from experiments.run_hsu_lizard import article_edges, article_partition
from experiments import lizard_alignment_features as align
from experiments import lizard_population_geometry as population
from experiments import lizard_registered_texture as texture
from experiments import lizard_unused_recapture_eval as frozen
from experiments.graphs import OUT, ROOT
from experiments.lizard_belly_eval import archive_partition
from experiments.lizard_dense_belly import PANELS, sources
from experiments.lizard_longitudinal_registration import verified
from experiments.lizard_recapture_evaluate import masks_for

DEST=OUT/'180_lizard_hsu_bridges'
ROLES=('cal','holdout','fresh130a','fresh130b','natural176','test')
METHODS=('both_quarter','geometry_quarter','both_floor')
LOCAL=[f'{det}_{name}' for det in ('aliked','sift') for name in align.LOCAL]
PREDICTORS=LOCAL+population.VOTES+population.GEOM


def paths(role):
    if role.endswith('176'):
        return frozen.DEST/role,frozen.DEST/'population',frozen.DEST,frozen.DEST/'rank132',frozen.DEST
    if role in texture.NEW:
        return texture.FRESH/role,texture.FRESH/'population',texture.FRESH,texture.DEST,texture.FRESH
    return OUTPUT if role=='test' else PANELS/role,texture.POP,texture.PRIOR,texture.DEST,frozen.REF


def setup(role):
    folder,_,_,_,saved=paths(role)
    prior=pd.read_csv(saved/f'{role}_predictions.csv',dtype=str).set_index('image_id')
    true=None
    core=prior.index
    if role.endswith('176'):
        photos=pd.read_csv(saved/'photos.csv',dtype=str).query('role==@role').set_index('image_id').loc[prior.index]
        true=photos.identity
        core=photos.index[photos.index.str.startswith('new176_')]
        assert len(core)==142
    elif role in texture.NEW:
        true=pd.read_csv(saved/'photos.csv',dtype=str).set_index('image_id').identity.loc[prior.index]
    elif role!='test':
        true=sources(role).identity.loc[prior.index]
    raw={}
    for det in ('aliked','sift'):
        with np.load(folder/f'{det}_matches.npz') as data:
            assert np.array_equal(data['image_ids'],prior.index)
            raw[det]={name:data[name] for name in ('pairs','counts','keypoints','matches')}
        d=raw[det]
        d['offsets']=np.searchsorted(d['matches'][:,0],np.arange(len(d['pairs'])+1))
    edges=raw['aliked']['pairs']
    assert np.array_equal(edges,raw['sift']['pairs']) and np.array_equal(edges,np.column_stack(np.triu_indices(len(prior),1)))
    on=article_edges(raw['aliked']['counts'],raw['sift']['counts'])
    base=article_partition(len(prior),edges,on)
    g=nx.Graph()
    g.add_nodes_from(range(len(prior)))
    g.add_edges_from(edges[on])
    assert adjusted_rand_score(components(g),base)==1 and adjusted_rand_score(base,prior.before)==1
    if role=='test':
        original=verified(OUT/'63_salamander_pattern').loc[prior.index]
        assert adjusted_rand_score(original,base)==1
    return prior,raw,base,g,true,core


def components(graph):
    result=np.empty(len(graph),int)
    for k,members in enumerate(nx.connected_components(graph)):
        result[list(members)]=k
    return result


def bridges(graph):
    patterns=[]
    for a,b in nx.bridges(graph.copy()):
        graph.remove_edge(a,b)
        one=nx.node_connected_component(graph,a)
        two=nx.node_connected_component(graph,b)
        graph.add_edge(a,b)
        assert not one.intersection(two)
        cross=sorted(tuple(sorted(pair)) for pair in product(one,two))
        patterns.append((a,b,len(one),len(two),cross))
    return patterns


def probabilities(frame, model_bank):
    features=np.log1p(frame[PREDICTORS].to_numpy())
    geom=model_bank['combined129'][0].predict_proba(features)[:,1]
    usable=frame.sites.ge(30)&frame.contrasts.ge(100)
    tex=np.full(len(frame),np.nan)
    if usable.any():
        body=frame.loc[usable,texture.FIELDS].to_numpy().copy()
        body[:,:2]=np.log1p(body[:,:2])
        tex[usable]=model_bank['rank132'][0].predict_proba(np.column_stack([features[usable],body]))[:,1]
    return geom,tex


def describe(role,raw,ids,selected,model_bank):
    _,votes,geom_archive,tex_archive,_=paths(role)
    pop=pd.read_csv(votes/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str}).set_index(['a','b'])
    geom_old=pd.read_csv(geom_archive/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str}).set_index(['a','b'])
    tex_old=pd.read_csv(tex_archive/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str}).set_index(['a','b'])
    members=sorted({i for pair in selected for i in pair})
    mask=dict(zip(members,masks_for(role,ids[members]),strict=True))
    images=dict(zip(members,texture.photos(role,ids[members]),strict=True))
    fn=texture.library()
    observations=[]
    for i,j in sorted(selected):
        a,b=ids[i],ids[j]
        ix=len(ids)*i-i*(i+1)//2+j-i-1
        stats=pop.loc[(a,b),population.VOTES+population.GEOM].to_dict()
        points={}
        for det in ('aliked','sift'):
            d=raw[det]
            assert tuple(d['pairs'][ix])==(i,j)
            u,v=d['matches'][d['offsets'][ix]:d['offsets'][ix+1],1:].T
            x,y=d['keypoints'][i,u],d['keypoints'][j,v]
            xi,yi=np.clip(np.rint(x).astype(int),0,511).T
            xj,yj=np.clip(np.rint(y).astype(int),0,511).T
            keep=mask[i][0][yi,xi].astype(bool)&mask[j][0][yj,xj].astype(bool)
            p,q=x[keep],y[keep]
            points[det]=p,q
            stats.update(zip([det+'_'+name for name in align.LOCAL],[d['counts'][ix],*align.measure_pair(p,q,None)[:3]],strict=True))
        def strength(det):
            return np.log1p(stats[det+'_inliers'])*np.sqrt(stats[det+'_spread'])
        best='sift' if strength('sift')>strength('aliked') else 'aliked'
        aligned=texture.landmarks(*points[best])
        t=texture.directions(fn,images[i],images[j],*aligned) if aligned is not None else np.zeros(len(texture.FIELDS))
        stats.update(zip(texture.FIELDS,t,strict=True))
        observations.append(dict(i=i,j=j,a=a,b=b,prior129=(a,b) in geom_old.index,prior132=(a,b) in tex_old.index,**stats))
    df=pd.DataFrame(observations)
    df['p129'],df['p132']=probabilities(df,model_bank)
    pair_index=pd.MultiIndex.from_frame(df[['a','b']])
    checks=[]
    for name,old,fields in [('129',geom_old,PREDICTORS),('132',tex_old,PREDICTORS+texture.FIELDS)]:
        take=pair_index.isin(old.index)
        target=old.loc[pair_index[take]]
        current=df.loc[take,fields].to_numpy(dtype=float)
        expected=target[fields].to_numpy(dtype=float)
        np.testing.assert_allclose(current,expected,rtol=3e-5,atol=2e-6)
        if name=='129':
            original=model_bank['combined129'][0].predict_proba(np.log1p(expected))[:,1]
            now=df.loc[take,'p129'].to_numpy()
        else:
            _,original=probabilities(target,model_bank)
            now=df.loc[take,'p132'].to_numpy()
        np.testing.assert_allclose(now,original,rtol=3e-5,atol=2e-6,equal_nan=True)
        checks.append(dict(role=role,model=name,crossing_pairs=len(df),in_archive=int(take.sum()),
                           complete_model=int(df['p'+name].notna().sum()),max_feature_difference=float(np.abs(current-expected).max()),
                           max_score_difference=float(np.nanmax(np.abs(now-original))) if np.isfinite(original).any() else 0.))
    return df.set_index(['i','j']),checks


def get_cutoffs(bridges):
    limits={}
    for col in ('p129','p132'):
        usable=[r for r in bridges if r[col+'_count']==r['size'] and r['true_pairs']>0]
        animals={v for r in usable for v in r['animals']}
        if len(animals)<3:
            limits[col]=dict(floor=None,quarter=None,bridges=len(usable),animals=len(animals))
            continue
        floor=float(min(r[col+'_max'] for r in usable))
        limits[col]=dict(floor=floor,quarter=floor/(4.-3.*floor),bridges=len(usable),animals=len(animals))
    return limits


def choose(row,rule,limits):
    if rule=='oracle':
        return row['true_pairs']==0
    cols=('p129',) if rule=='geometry_quarter' else ('p129','p132')
    level='floor' if rule=='both_floor' else 'quarter'
    return all(row[col+'_count']==row['size'] and limits[col][level] is not None and row[col+'_max']<limits[col][level] for col in cols)


def compare(role,rule,g,records,base,prior,truth,core,limits):
    applied=g.copy()
    for r in records:
        if choose(r,rule,limits):
            applied.remove_edge(r['left_node'],r['right_node'])
    pred=components(applied)
    rows,changes=[],[]
    for name,ids in [('all',prior.index)]+([('new_identities',core)] if role=='natural176' else []):
        loc=prior.index.get_indexer(ids)
        u,v=np.triu_indices(len(ids),1)
        ix,jx=loc[u],loc[v]
        before=base[ix]==base[jx]
        after=pred[ix]==pred[jx]
        assert not np.any(~before&after)
        cut=before&~after
        row=dict(role=role,rule=rule,cohort=name,images=len(ids),baseline_pairs=int(before.sum()),removed=int(cut.sum()))
        if truth is not None:
            y=truth.loc[ids].to_numpy()
            same=y[u]==y[v]
            original_ari=adjusted_rand_score(y,base[loc])
            errors=int((before&~same).sum())
            fixed=int((cut&~same).sum())
            row.update(baseline_errors=errors,removed_wrong=fixed,removed_true=int((cut&same).sum()),base_ari=original_ari,
                       delta=adjusted_rand_score(y,pred[loc])-original_ari,sensitivity=fixed/errors if errors else None)
        rows.append(row)
        if name=='all':
            for i,j in zip(ix[cut],jx[cut],strict=True):
                changes.append(dict(role=role,rule=rule,a=prior.index[i],b=prior.index[j],correct=None if truth is None else truth.iloc[i]!=truth.iloc[j]))
    return rows,changes,pred


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(129)
    model_bank=frozen.models()
    scores,bridges_all,coverage,evaluation,changed,history,baseline=[],[],[],[],[],[],[]
    limits=None
    for role in ROLES:
        prior,raw,base,g,true,core=setup(role)
        patterns=bridges(g)
        selected=set(pair for *_,cross in patterns for pair in cross)
        audited,checks=describe(role,raw,prior.index,selected,model_bank)
        coverage.extend(checks)
        scores.append(audited.reset_index().assign(role=role))
        records=[]
        u,v=np.triu_indices(len(prior),1)
        same=base[u]==base[v]
        false=None if true is None else same&(true.to_numpy()[u]!=true.to_numpy()[v])
        baseline.append(dict(role=role,hsu_edges=g.number_of_edges(),hsu_pairs=int(same.sum()),hsu_wrong=None if false is None else int(false.sum()),
                             bridges=len(patterns),reachable_pairs=len(selected),complete_129=len(audited),complete_132=int(audited.p132.notna().sum()),
                             graph_ari_against_archive=adjusted_rand_score(prior.before,base)))
        for a,b,l,r,edges in patterns:
            d=audited.loc[edges]
            animals=() if true is None else tuple(sorted({true.iloc[i] for i,j in edges if true.iloc[i]==true.iloc[j]}))
            n_true=None if true is None else sum(true.iloc[i]==true.iloc[j] for i,j in edges)
            detail=dict(role=role,left_node=a,right_node=b,left=prior.index[a],right=prior.index[b],small=min(l,r),large=max(l,r),
                        size=len(edges),true_pairs=n_true,animals=animals)
            for col in ('p129','p132'):
                detail[col+'_max']=d[col].max()
                detail[col+'_count']=int(d[col].notna().sum())
            records.append(detail)
        if role=='cal':
            limits=get_cutoffs(records)
            (DEST/'cuts.json').write_text(json.dumps(limits,indent=2)+'\n')
        output=prior[['before']].copy()
        for rule in (*METHODS,*(('oracle',) if true is not None else ())):
            stat,links,pred=compare(role,rule,g,records,base,prior,true,core,limits)
            evaluation.extend(stat)
            changed.extend(links)
            output[rule]=pred
            if role=='test':
                history.append(archive_partition(prior.index,base,pd.Series(pred,index=prior.index)).assign(rule=rule))
        for r in records:
            r.update({method:choose(r,method,limits) for method in METHODS})
        bridges_all.extend(records)
        output.to_csv(DEST/f'{role}_predictions.csv')
        print(role,'edges',g.number_of_edges(),'bridges',len(patterns),'full crossing geometry',len(selected),flush=True)
    pd.concat(scores).to_csv(DEST/'crossing_scores.csv',index=False)
    for name,value in [('baseline',baseline),('bridges',bridges_all),('evaluation',evaluation),('reproduction',coverage)]:
        pd.DataFrame(value).to_csv(DEST/f'{name}.csv',index=False)
    pd.DataFrame(changed,columns=['role','rule','a','b','correct']).to_csv(DEST/'removed_pairs.csv',index=False)
    h=pd.concat(history)
    h.to_csv(DEST/'history.csv',index=False)
    remote=pd.read_csv(frozen.REF/'kaggle_history.csv').query("status=='COMPLETE'")
    anchor=pd.read_csv(frozen.REF/'history_candidate.csv',dtype={'image_id':str}).set_index('image_id').candidate
    saved=pd.read_csv(DEST/'test_predictions.csv',dtype={'image_id':str}).set_index('image_id')
    a,b=np.triu_indices(len(saved),1)
    reference=anchor.loc[saved.index].to_numpy()
    reports=[]
    for rule in METHODS:
        v=saved[rule].to_numpy()
        d=int(((v[a]==v[b])!=(reference[a]==reference[b])).sum())
        exact=h[h.rule==rule].set_index('ref')
        for r in remote.itertuples():
            available=r.ref in exact.index
            if available:
                assert r.sha256==exact.at[r.ref,'sha256']
            lower=int(exact.at[r.ref,'different_from_candidate']) if available else abs(int(r.different)-d)
            reports.append(dict(rule=rule,ref=r.ref,actual_csv=available,lower_bound=lower,anchor_difference=r.different))
    pd.DataFrame(reports).to_csv(DEST/'complete_history.csv',index=False)
    measures=pd.DataFrame(evaluation)
    decision={}
    for rule in METHODS:
        held=measures.query("role not in ['cal','test'] and cohort=='all' and rule==@rule")
        test=measures.query("role=='test' and rule==@rule").iloc[0]
        n=int(held.removed.sum())
        fixed=int(held.removed_wrong.sum())
        fresh=int((held.removed_wrong>0).sum())
        closest=int(h[h.rule==rule].different_from_candidate.min())
        decision[rule]=dict(held_removed=n,held_correct=fixed,held_repaired_panels=fresh,held_min_delta=float(held.delta.min()),
                            test_removed=int(test.removed),closest_historical_pairs=closest,
                            supported=bool(fresh>1 and held.delta.min()>=0 and n and fixed/n>=.95 and closest>0 and test.removed>0))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(pd.DataFrame(baseline).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
