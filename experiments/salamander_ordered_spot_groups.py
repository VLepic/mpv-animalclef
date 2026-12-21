"""Cross-fit the yellow-island classifier and apply it to the exact 107/146 parents."""
from collections import Counter, defaultdict
from itertools import product
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META, OUT
from experiments.salamander_dorsal_linkage import pigments
from experiments.salamander_large_dorsal import profiles
from experiments.salamander_mixed_vote import prepare
from experiments.salamander_ordered_spots import DEST,FIELDS
from experiments.salamander_full_parent import disagreements

BRANCHES=('control','islands','joint')
STAGES=('107','146')


def physical(ids):
    with np.load(DEST/'alignments.npz') as data:
        keys=pd.Index(data['ids'])
        idx=keys.get_indexer(ids)
        assert idx.min()>=0 and keys.is_unique
        a,b=np.triu_indices(len(ids),1)
        lookup=squareform(np.arange(len(data['values']),dtype='int32'))[idx[a],idx[b]]
        features=pd.DataFrame(data['values'][lookup],columns=FIELDS)
    return features


def sources():
    main,patterns=pigments()
    ids=pd.Index(main)
    all_ids,archived=prepare()
    p=all_ids.get_indexer(ids)
    assert p.min()>=0
    a,b=np.triu_indices(len(ids),1)
    control=pd.DataFrame({k:m[p[a],p[b]] for k,m in archived.items()})
    for k,m in patterns.items():
        control[k]=m[a,b]
    new=physical(ids)
    return ids,control,new,a,b


def load_parents(routes):
    parents={}
    checks=[]
    for panel in routes:
        if panel in ('test','new0','new1','holdout'):
            ref=pd.read_csv(OUT/'148_salamander_joint_ari'/f'{panel}_density107.csv').set_index('image_id')
            archive=pd.read_csv(OUT/'146_salamander_majority'/f'{panel}_predictions.csv').set_index('image_id')
            for col,method in [('before','before'),('majority','after')]:
                diff=disagreements(archive[col].loc[ref.index].to_numpy(),ref[method].to_numpy())
                assert diff==0,(panel,col,diff)
                checks.append(dict(panel=panel,reference='146_'+col,differences=diff))
            parents[panel]={'107':ref.before.astype(str),'146':ref.after.astype(str)}
        else:
            folder=OUT/'147_salamander_mixed_panels'
            stage=pd.read_csv(folder/f'{panel}_stages.csv').set_index('image_id').density107
            final=pd.read_csv(folder/f'{panel}_predictions.csv').set_index('image_id').majority
            parents[panel]={'107':stage.astype(str),'146':final.loc[stage.index].astype(str)}
        archived=pd.read_csv(OUT/'161_salamander_anonymous_glands'/f'{panel}_predictions.csv').set_index('image_id').before
        f=parents[panel]['146']
        diff=disagreements(archived.loc[f.index].to_numpy(),f.to_numpy())
        assert not diff
        checks.append(dict(panel=panel,reference='161_input',differences=diff))
    for stage,where in [('107',OUT/'107_salamander_density_repeats/odevzdani'),
                         ('146',OUT/'146_salamander_majority/s_opakovanou_hustotou')]:
        manifest=json.loads((where/'manifest.json').read_text())
        path=where/manifest['filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
        if stage=='107':
            receipt=json.loads((where/'kaggle_result.json').read_text())
            assert receipt['downloaded_sha256']==manifest['sha256']
        full=pd.read_csv(path).set_index('image_id').cluster
        ref=parents['test'][stage]
        n=disagreements(ref.to_numpy(),full.loc[ref.index].to_numpy())
        assert n==0,(stage,n)
        checks.append(dict(panel='test',reference='csv_'+stage,differences=n))
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    return parents


def threshold(scores, truth, names):
    order=np.argsort(-scores,kind='stable')
    rank=scores[order]
    hits=truth[order]
    good=np.cumsum(hits,dtype=int)
    count=np.arange(1,len(order)+1)
    diverse=pd.Series(names[order][hits]).duplicated()
    first=np.zeros(len(order),dtype=int)
    first[hits]=~diverse.to_numpy()
    animals=np.cumsum(first)
    end=np.r_[rank[:-1]!=rank[1:],True]
    ok=np.flatnonzero(end & (good>=.97*count) & (animals>=5))
    if not len(ok):
        return None,0,0,0
    best=max(ok,key=lambda k:(good[k],good[k]/count[k],rank[k]))
    return float(rank[best]),int(good[best]),int(count[best]),int(animals[best])


def learn():
    ids,old,new,a,b=sources()
    factors,routes=profiles()
    labels=META.identity.loc[ids].to_numpy()
    same=(labels[a]==labels[b]) & pd.notna(labels[a])
    spatial=(new.hits.ge(3)&new.regions.ge(2)).to_numpy()
    cols={k:list(f.columns) for k,f in [('control',old),('islands',new)]}
    cols['joint']=cols['control']+cols['islands']
    all_features=pd.concat([old,new],axis=1)
    saved,cal=[],[]
    import joblib
    models={}
    for fold,(_,split,_) in factors.items():
        assert set(META.identity.loc[split['fit']]).isdisjoint(META.identity.loc[split['cal']])
        fitting=ids.isin(split['fit'])
        calibrating=ids.isin(split['cal'])
        fit=fitting[a]&fitting[b]
        eligible=calibrating[a]&calibrating[b]&spatial
        for branch in BRANCHES:
            x=all_features[cols[branch]].to_numpy(dtype=np.float64)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x[fit],same[fit])
            scores=model.decision_function(x[eligible])
            cut,g,n,an=threshold(scores,same[eligible],labels[a[eligible]])
            saved.append(dict(fold=fold,method=branch,cut=cut,fit=int(fit.sum()),fit_true=int(same[fit].sum()),
                              cal_eligible=int(eligible.sum()),eligible_positive=int(same[eligible].sum()),correct=g,total=n,animals=an,
                              cal_ap=average_precision_score(same[eligible],scores)))
            models[fold,branch]=(model,cols[branch])
    joblib.dump(models,DEST/'pair_models.joblib')
    pd.DataFrame(saved).to_csv(DEST/'thresholds.csv',index=False)


def rank_groups(parent,ids,S,D):
    # Score the complete group; every other all-dorsal group remains a competing candidate.
    frame=parent[parent.index.isin(ids)].sort_values(kind='stable')
    codes,names=pd.factorize(frame)
    starts=np.flatnonzero(np.r_[True,np.diff(codes)!=0])
    sizes=np.diff(np.r_[starts,len(frame)])
    complete=parent.value_counts()[names].to_numpy()==sizes
    pos=ids.get_indexer(frame.index)
    grouped=np.minimum.reduceat(np.minimum.reduceat(S[np.ix_(pos,pos)],starts),starts,axis=1)
    proven=np.logical_and.reduceat(np.logical_and.reduceat(D[np.ix_(pos,pos)],starts),starts,axis=1)
    grouped[~complete,:]=-np.inf
    grouped[:,~complete]=-np.inf
    np.fill_diagonal(grouped,-np.inf)
    idx=np.arange(len(names))
    best=grouped.argmax(axis=1)
    first=grouped[idx,best]
    second=np.partition(grouped,-2,axis=1)[:,-2]
    distinct=first>second
    accept=(idx<best)&(best[best]==idx)&distinct&distinct[best]&complete&complete[best]&(sizes<=4)&(sizes[best]<=4)&proven[idx,best]
    votes=[]
    for i in np.flatnonzero(accept):
        j=best[i]
        one,two=sorted((names[i],names[j]))
        votes.append(dict(one=one,two=two,score=first[i],margin=min(first[i]-second[i],first[j]-second[j])))
    return votes


def assess():
    import joblib
    ids,old,new,a,b=sources()
    all_features=pd.concat([old,new],axis=1)
    spatial=(new.hits.ge(3)&new.regions.ge(2)).to_numpy()
    fixed=(new.hits.ge(5)&new.regions.ge(3)&new.hit_fraction.ge(.5)).to_numpy()
    factors,routes=profiles()
    parents=load_parents(routes)
    prior=joblib.load(DEST/'pair_models.joblib')
    cuts=pd.read_csv(DEST/'thresholds.csv').set_index(['fold','method']).cut
    votes=defaultdict(Counter)
    direct=defaultdict(dict)
    stages={panel:d['146'].index for panel,d in parents.items()}
    active={}
    for panel,index in stages.items():
        index=index[index.isin(ids)]
        p=ids.get_indexer(index)
        u,v=np.triu_indices(len(p),1)
        active[panel]=(index,u,v,squareform(np.arange(len(a),dtype='int32'))[p[u],p[v]])
        for key in [*BRANCHES,'fixed']:
            direct[panel][key]=np.zeros(len(u),dtype=np.int8)
    log=[]
    for fold,(_,split,_) in factors.items():
        names=set(META.identity.loc[split['fit'].union(split['cal'])])
        for branch in [*BRANCHES,'fixed']:
            if branch=='fixed':
                logits=new.normalized.to_numpy()
                take=fixed
            else:
                model,cols=prior[fold,branch]
                logits=model.decision_function(all_features[cols].to_numpy(dtype=np.float64))
                cut=cuts.at[(fold,branch)]
                take=spatial&(logits>=cut) if pd.notna(cut) else np.zeros(len(a),bool)
            S=squareform(logits)
            D=squareform(take)
            for panel,paths in routes.items():
                if fold not in paths:
                    continue
                assert names.isdisjoint(META.identity.loc[stages[panel]].dropna())
                index,u,v,loc=active[panel]
                direct[panel][branch]+=take[loc].astype(np.int8)
                for stage in STAGES:
                    for case in rank_groups(parents[panel][stage],ids,S,D):
                        log.append(dict(panel=panel,stage=stage,method=branch,fold=fold,**case))
                        votes[panel,stage,branch][case['one'],case['two']]+=1
    pd.DataFrame(log).to_csv(DEST/'group_votes.csv.gz',index=False)
    rows,changes,raw,outside,examples=[],[],[],[],[]
    for panel,base in parents.items():
        index,u,v,_=active[panel]
        known=META.identity.loc[index]
        y=known.to_numpy()
        for branch,hits in direct[panel].items():
            choose=hits>=2
            both=known.notna().to_numpy()[u]&known.notna().to_numpy()[v]
            raw.append(dict(panel=panel,method=branch,all_dorsal=len(index),pairs=int(choose.sum()),labelled=int((choose&both).sum()),
                            correct=int((choose&both&(y[u]==y[v])).sum()),all_known_positives=int((both&(y[u]==y[v])).sum())))
        for stage,parent in base.items():
            groups=parent.loc[index].to_numpy()
            across=groups[u]!=groups[v]
            for branch,ballots in direct[panel].items():
                choose=(ballots>=2)&across
                both=known.notna().to_numpy()[u]&known.notna().to_numpy()[v]
                eligible=choose&both
                outside.append(dict(panel=panel,stage=stage,method=branch,all_pairs=int(choose.sum()),labelled=int(eligible.sum()),
                                    correct=int((eligible&(y[u]==y[v])).sum()),known_positives=int((across&both&(y[u]==y[v])).sum())))
                if panel=='test' and branch in ('joint','control','islands'):
                    sizes=parent.value_counts()
                    for k in np.flatnonzero(choose):
                        examples.append(dict(method=branch,stage=stage,a=index[u[k]],b=index[v[k]],votes=int(ballots[k]),
                                             size_a=int(sizes.at[groups[u[k]]]),size_b=int(sizes.at[groups[v[k]]])))
            output=parent.to_frame('before')
            for branch in [*BRANCHES,'fixed']:
                kept=[v for v,n in votes[panel,stage,branch].items() if n>=2]
                assert len({k for v in kept for k in v})==2*len(kept)
                pred=parent.replace({v:u for u,v in kept}); output[branch]=pred
                assert pred.nunique()==parent.nunique()-len(kept)
                for one,two in kept:
                    x=parent.index[parent==one]; z=parent.index[parent==two]
                    for i,j in product(x,z):
                        ta,tb=META.identity.loc[[i,j]]
                        has=pd.notna(ta) and pd.notna(tb)
                        i,j=sorted((i,j))
                        changes.append(dict(panel=panel,stage=stage,method=branch,one=one,two=two,a=i,b=j,known=has,
                                            correct=bool(ta==tb) if has else None,animal=ta if has and ta==tb else None,
                                            small=min(len(x),len(z)),large=max(len(x),len(z))))
                obs=[r for r in changes if r['panel']==panel and r['stage']==stage and r['method']==branch]
                truth=META.identity.loc[parent.index]
                for cohort,sel in [('all',truth.notna()),('outside_gallery',truth.notna()&~META.known_in_gallery.loc[parent.index])]:
                    idx=parent.index[sel]; row=dict(panel=panel,stage=stage,method=branch,cohort=cohort,photos=len(idx),
                                      all_groups=len(kept),all_pairs=len(obs))
                    if len(idx):
                        good=set(idx)
                        changed=[r for r in obs if r['a'] in good and r['b'] in good]
                        ari=adjusted_rand_score(truth.loc[idx],pred.loc[idx]); before=adjusted_rand_score(truth.loc[idx],parent.loc[idx])
                        row.update(known_pairs=len(changed),correct=sum(r['correct'] is True for r in changed),ari=ari,before_ari=before,delta=ari-before)
                    rows.append(row)
            output.to_csv(DEST/f'{panel}_{stage}_predictions.csv')
    stats=pd.DataFrame(rows)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(raw).to_csv(DEST/'direct.csv',index=False)
    pd.DataFrame(outside).to_csv(DEST/'direct_external.csv',index=False)
    pd.DataFrame(examples).to_csv(DEST/'test_external_pairs.csv.gz',index=False)
    added=pd.DataFrame(changes,columns=['panel','stage','method','one','two','a','b','known','correct','animal','small','large'])
    added.to_csv(DEST/'added_pairs.csv.gz',index=False)
    summary=[]
    for stage in STAGES:
        target=stats[(stats.stage==stage)&(stats.cohort=='all')]
        for branch in [*BRANCHES,'fixed']:
            local=target[target.method==branch].set_index('panel')
            pairs=added[(added.stage==stage)&(added.method==branch)&added.known]
            full=pairs[pairs.panel.isin(['holdout','new0','new1'])].drop_duplicates(['a','b'])
            mixed=pairs[~pairs.panel.isin(['holdout','new0','new1'])].drop_duplicates(['a','b'])
            d=local.loc[['new0','new1'],'delta']
            qualify=bool(len(full) and full.correct.mean()>=.95 and full.animal.nunique()>=3 and local.at['holdout','delta']>0 and
                         d.min()>=0 and d.max()>0 and local.loc[local.index.str.contains('uniform|neighbours'),'delta'].min()>=0 and
                         local.at['test','all_pairs']>0)
            summary.append(dict(stage=stage,method=branch,unique_full=len(full),correct_full=int(full.correct.sum()),
                                animals=full.animal.nunique(),unique_mixed=len(mixed),correct_mixed=int(mixed.correct.sum()),
                                test_pairs=int(local.at['test','all_pairs']),qualifies=qualify))
    summary=pd.DataFrame(summary)
    summary.to_csv(DEST/'summary.csv',index=False)
    (DEST/'decision.json').write_text(json.dumps(summary.query("method=='joint'").set_index('stage').qualifies.to_dict(),indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['learn','assess'])
    {'learn':learn,'assess':assess}[parser.parse_args().stage]()
