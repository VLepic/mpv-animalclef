"""Cross-fit the two-view neck measurement and score every relation created in 107/146."""
from collections import Counter,defaultdict
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META,OUT
from experiments.conditional_submission import verified
from experiments.salamander_gland_registration import arrays
from experiments.salamander_large_dorsal import profiles
from experiments.salamander_neck_registration import DEST,FIELDS
from experiments.salamander_ordered_spot_groups import threshold
from experiments.salamander_full_parent import disagreements

BRANCHES=('body','neck','joint','fixed')
STAGES=(107,146)
RULES=('all','best')
PREV=OUT/'187_salamander_ordered_spots'


def load_data():
    with np.load(DEST/'registration.npz') as data:
        top=pd.Index(data['top']); side=pd.Index(data['right_ids'])
        right=data['right'].astype('f')
        wrong=data['wrong'].astype('f')
    n=len(top)
    pixels=np.concatenate([right,wrong,right-wrong],axis=2)
    order=top.append(side)
    vectors=[arrays(order,OUT/folder,col) for folder,col in [
             ('62_reference_gallery/salamander/miew.npz','vectors'),('60_species_lora/salamander/vectors.npz','frozen')]]
    body=np.stack([m[:n]@m[n:].T for m in vectors],axis=-1)
    visible=(right[:,:,5]>0)&(wrong[:,:,5]>0)
    colors=(right[:,:,1]+right[:,:,3])/2
    oppos=(wrong[:,:,1]+wrong[:,:,3])/2
    proper=visible&(colors>=oppos)
    fixed=proper&(colors>oppos)&(right[:,:,2]>0)&(right[:,:,4]>0)
    features={'body':body,'neck':pixels,'joint':np.concatenate([body,pixels],axis=2)}
    return top,side,features,visible,proper,fixed,colors,oppos


def parents(routes):
    result={}; checks=[]
    for panel in routes:
        if panel in ('test','new0','new1','holdout'):
            df=pd.read_csv(OUT/'148_salamander_joint_ari'/f'{panel}_density107.csv').set_index('image_id')
            base={107:df.before,146:df.after}
        else:
            folder=OUT/'147_salamander_mixed_panels'
            base={107:pd.read_csv(folder/f'{panel}_stages.csv').set_index('image_id').density107,
                  146:pd.read_csv(folder/f'{panel}_predictions.csv').set_index('image_id').majority}
        for stage,group in base.items():
            prior=pd.read_csv(PREV/f'{panel}_{stage}_predictions.csv').set_index('image_id').before
            diff=disagreements(group.to_numpy(),prior.loc[group.index].to_numpy())
            assert diff==0 and set(group.index)==set(prior.index)
            checks.append(dict(panel=panel,stage=stage,differences=diff))
        result[panel]={k:g.astype(str) for k,g in base.items()}
    for stage,d in [(107,'107_salamander_density_repeats/odevzdani'),(146,'146_salamander_majority/s_opakovanou_hustotou')]:
        folder=OUT/d
        if stage==107:
            _,csv=verified(folder)
        else:
            import hashlib
            manifest=json.loads((folder/'manifest.json').read_text())
            csv=folder/manifest['filename']
            assert hashlib.sha256(csv.read_bytes()).hexdigest()==manifest['sha256']
        pred=pd.read_csv(csv).set_index('image_id').cluster
        g=result['test'][stage]
        assert disagreements(g.to_numpy(),pred.loc[g.index].to_numpy())==0
        checks.append(dict(panel='full_csv',stage=stage,differences=0))
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    return result


def pure_groups(parent,ids):
    frame=parent.loc[parent.index.intersection(ids)].sort_values(kind='stable')
    sizes=frame.value_counts()
    complete=sizes.index[sizes.eq(parent.value_counts().loc[sizes.index])]
    frame=frame[frame.isin(complete)]
    codes,names=pd.factorize(frame)
    starts=np.flatnonzero(np.r_[True,np.diff(codes)!=0])
    return ids.get_indexer(frame.index),starts,names,np.diff(np.r_[starts,len(frame)])


def propose(top_groups,side_groups,scores,accept,rule):
    a,u,g,n=top_groups
    b,v,h,m=side_groups
    if len(g)<2 or len(h)<2:
        return []
    def reduce(op,x):
        return op.reduceat(op.reduceat(x[np.ix_(a,b)],u),v,axis=1)
    if rule=='all':
        group=reduce(np.minimum,scores)
        confirmed=reduce(np.logical_and,accept)
    else:
        group=reduce(np.maximum,scores)
        # Compare the highest-scoring accepted pair against the unrestricted best pair.
        accepted=reduce(np.maximum,np.where(accept,scores,-np.inf))
        confirmed=np.isfinite(accepted)&(accepted==group)
    j=group.argmax(axis=1)
    i=np.arange(len(g))
    ix=np.flatnonzero((group.argmax(axis=0)[j]==i)&(group[i,j]>np.partition(group,-2,axis=1)[:,-2])&
             (group[i,j]>np.partition(group,-2,axis=0)[-2,j])&(n<=5)&(m[j]<=5)&confirmed[i,j])
    return [(g[k],h[j[k]]) for k in ix]


def union_groups(base,other):
    codes,names=pd.factorize(base)
    links=pd.DataFrame({'a':codes,'b':other.loc[base.index].to_numpy()}).drop_duplicates()
    left=links.a.to_numpy()
    right=links.groupby('b').a.transform('first').to_numpy()
    graph=coo_matrix((np.ones(len(left)),(left,right)),shape=(len(names),len(names)))
    _,g=connected_components(graph,directed=False)
    return pd.Series(g[codes],index=base.index)


def process():
    top,side,features,visible,proper,fixed,colors,oppos=load_data()
    factors,routes=profiles()
    before=parents(routes)
    names1=META.identity.loc[top].to_numpy();names2=META.identity.loc[side].to_numpy()
    known=pd.notna(names1)[:,None]&pd.notna(names2)[None,:]
    same=known&(names1[:,None]==names2[None,:])
    grid=lambda ids:np.ix_(np.flatnonzero(top.isin(ids)),np.flatnonzero(side.isin(ids)))
    index={p:grid(base[107].index) for p,base in before.items()}
    group_indices={(p,s):(pure_groups(g,top[i[0].ravel()]),pure_groups(g,side[i[1].ravel()]))
                   for p,base in before.items() for s,g in base.items() for i in [index[p]]}
    ballots=defaultdict(Counter)
    direct={(p,b):np.zeros((len(i[0]),i[1].size),dtype='int8') for p,i in index.items() for b in BRANCHES}
    quality=[]; models=[]; rawquality=[]
    columns={'body':['miew','mega'],'neck':[s+'_'+f for s in ('right','opposite','diff') for f in FIELDS]}
    columns['joint']=columns['body']+columns['neck']
    for fold,(_,split,_) in factors.items():
        fit,cal=(grid(split[s]) for s in ('fit','cal'))
        learned=set(META.identity.loc[split['fit']])
        calib=set(META.identity.loc[split['cal']])
        assert learned.isdisjoint(calib)
        for method in BRANCHES:
            cut=None
            if method=='fixed':
                scores=colors
                endorsed=fixed
                available=visible
            else:
                x=features[method]
                available=np.ones_like(known) if method=='body' else visible
                physical=available if method=='body' else proper
                subset=available[fit]
                assert known[fit].all() and known[cal].all()
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x[fit][subset],same[fit][subset])
                scaler,classifier=model.steps[0][1],model.steps[1][1]
                coef=classifier.coef_[0]/scaler.scale_
                offset=classifier.intercept_[0]-scaler.mean_@coef
                scores=(x@coef.astype('f')+offset).astype('f')
                valid=physical[cal]
                valid_targets=same[cal][valid]
                labels=np.broadcast_to(names1[cal[0]],valid.shape)
                cut,correct,total,animals=threshold(scores[cal][valid],valid_targets,labels[valid])
                endorsed=physical&(scores>=cut) if cut is not None else np.zeros_like(known)
                quality.append(dict(fold=fold,method=method,fit=int(subset.sum()),fit_true=int(same[fit][subset].sum()),
                    cal=int(valid.sum()),positive=int(valid_targets.sum()),cal_ap=average_precision_score(valid_targets,scores[cal][valid]),
                    cut=cut,correct=correct,accepted=total,animals=animals))
                models.extend(dict(fold=fold,method=method,variable=k,coefficient=v)
                              for k,v in zip(['intercept']+columns[method],[offset]+list(coef),strict=True))
            for panel,which in routes.items():
                if fold not in which:continue
                h=index[panel]
                names=set(META.identity.loc[before[panel][107].index].dropna())
                assert (learned|calib).isdisjoint(names)
                selected=endorsed[h]
                direct[panel,method]+=selected
                sub=np.where(available[h],scores[h],-np.inf)
                marked=available[h]&known[h]
                if marked.any():
                    rawquality.append(dict(panel=panel,fold=fold,method=method,pairs=int(marked.sum()),positives=int(same[h][marked].sum()),
                                ap=average_precision_score(same[h][marked],sub[marked])))
                for stage in STAGES:
                    for rule in RULES:
                        found=propose(*group_indices[panel,stage],sub,selected,rule)
                        ballots[panel,stage,method,rule].update(found)
    pd.DataFrame(quality).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(models).to_csv(DEST/'models.csv',index=False)
    pd.DataFrame(rawquality).to_csv(DEST/'ranking.csv',index=False)
    direct_stats=[]; observations=[]; pair_rows=[]; group_rows=[]; external=[]; interactions=[]; anatomy=[]
    for panel,base in before.items():
        h=index[panel]; a=top[h[0].ravel()]; b=side[h[1].ravel()]
        annotated=known[h]; truth=same[h]; both=visible[h]
        for label,valid in [('correct',annotated&truth&both),('different',annotated&~truth&both),('unknown',~annotated&both)]:
            if valid.any():
                pr,op=colors[h][valid],oppos[h][valid]
                anatomy.append(dict(panel=panel,kind=label,observed=int(valid.sum()),mean_right=pr.mean(),mean_opposite=op.mean(),
                                    right_wins=int((pr>op).sum()),right_fraction=(pr>op).mean()))
        for stage,parent in base.items():
            prior=pd.read_csv(PREV/f'{panel}_{stage}_predictions.csv').set_index('image_id').joint
            labels=META.identity.loc[parent.index]
            ga,gb=parent.loc[a].to_numpy(),parent.loc[b].to_numpy()
            across=ga[:,None]!=gb[None,:]; group_sizes=parent.value_counts()
            preds=parent.to_frame('before')
            for method in BRANCHES:
                votes=direct[panel,method]
                take=votes>=2
                for role,mask in [('direct',take),('between',take&across)]:
                    direct_stats.append(dict(panel=panel,stage=stage,method=method,role=role,top=len(a),side=len(b),
                                      predicted=int(mask.sum()),known=int((mask&annotated).sum()),correct=int((mask&truth).sum()),
                                      possible_true=int((truth&(across if role=='between' else True)).sum())))
                if method=='joint' or panel=='test':
                    for r,c in zip(*np.where(take&across),strict=True):
                        external.append(dict(panel=panel,stage=stage,method=method,top=a[r],right=b[c],votes=votes[r,c],
                                    top_size=group_sizes[ga[r]],side_size=group_sizes[gb[c]],proper=proper[h][r,c],
                                    correct=bool(truth[r,c]) if annotated[r,c] else None))
                for rule in RULES:
                    chosen=[edge for edge,n in ballots[panel,stage,method,rule].items() if n>=2]
                    assert len({k for edge in chosen for k in edge})==2*len(chosen)
                    pred=parent.replace({v:u for u,v in chosen}); preds[f'{method}_{rule}']=pred
                    assert pred.nunique()==parent.nunique()-len(chosen)
                    rows=[]
                    for u,v in chosen:
                        g=parent.index[parent==u]; z=parent.index[parent==v]
                        for i,j in product(g,z):
                            a1,b1=labels.loc[[i,j]]
                            observed=pd.notna(a1) and pd.notna(b1)
                            rows.append(dict(panel=panel,stage=stage,method=method,rule=rule,top=i,right=j,
                                  top_size=len(g),side_size=len(z),known=observed,correct=bool(a1==b1) if observed else None,
                                  animal=a1 if observed and a1==b1 else None))
                    pair_rows.extend(rows)
                    for edge,n in ballots[panel,stage,method,rule].items():
                        group_rows.append(dict(panel=panel,stage=stage,method=method,rule=rule,top_group=edge[0],right_group=edge[1],votes=n))
                    for cohort,sel in [('labelled',labels.notna()),('outside_gallery',labels.notna()&~META.known_in_gallery.loc[parent.index])]:
                        ix=parent.index[sel]; present=set(ix); relevant=[o for o in rows if o['top'] in present and o['right'] in present]
                        data=dict(panel=panel,stage=stage,method=method,rule=rule,cohort=cohort,groups=len(chosen),pairs=len(rows),
                                  photos=len(ix),known=len(relevant),correct=sum(r['correct'] for r in relevant))
                        if len(ix):
                            start=adjusted_rand_score(labels.loc[ix],parent.loc[ix]); end=adjusted_rand_score(labels.loc[ix],pred.loc[ix])
                            data.update(before=start,after=end,delta=end-start)
                        observations.append(data)
                    if method=='joint' and rule=='all':
                        joined=union_groups(prior.loc[parent.index],pred)
                        ix=labels.dropna().index
                        def count(groups):
                            n=groups.value_counts(); return int((n*(n-1)//2).sum())
                        delta=adjusted_rand_score(labels.loc[ix],joined.loc[ix])-adjusted_rand_score(labels.loc[ix],prior.loc[ix]) if len(ix) else None
                        interactions.append(dict(panel=panel,stage=stage,changes187=count(prior)-count(parent),changes191=len(rows),
                            combined=count(joined)-count(parent),beyond187=count(joined)-count(prior),delta_over187=delta))
            preds.to_csv(DEST/f'{panel}_{stage}_predictions.csv')
    meta=dict(direct=direct_stats,group_votes=group_rows,external_pairs=external,changed_pairs=pair_rows,
              evaluation=observations,combined187=interactions,laterality=anatomy)
    for name,val in meta.items():
        ext='.csv.gz' if name in ('group_votes','changed_pairs','external_pairs') else '.csv'
        pd.DataFrame(val).to_csv(DEST/(name+ext),index=False)
    df=pd.DataFrame(pair_rows); performance=pd.DataFrame(observations)
    summary=[]
    for stage,method,rule in product(STAGES,BRANCHES,RULES):
        scoped=df[(df.stage==stage)&(df.method==method)&(df.rule==rule)&df.known]
        full=scoped[scoped.panel.isin(['new0','new1','holdout'])].drop_duplicates(['top','right'])
        mixed=scoped[~scoped.panel.isin(['new0','new1','holdout'])].drop_duplicates(['top','right'])
        loc=performance[(performance.stage==stage)&(performance.method==method)&(performance.rule==rule)&(performance.cohort=='labelled')].set_index('panel')
        d=loc.loc[['new0','new1'],'delta']
        qualified=(len(full)>0 and full.correct.mean()>=.95 and full.animal.nunique()>=3 and loc.at['holdout','delta']>0
                   and d.min()>=0 and d.max()>0 and loc.loc[loc.index.str.contains('uniform|neighbours'),'delta'].min()>=0 and loc.at['test','pairs']>0)
        summary.append(dict(stage=stage,method=method,rule=rule,known_full=len(full),correct_full=int(full.correct.sum()),
                        animals=full.animal.nunique(),known_mixed=len(mixed),correct_mixed=int(mixed.correct.sum()),test=loc.at['test','pairs'],qualified=qualified))
    out=pd.DataFrame(summary)
    out.to_csv(DEST/'summary.csv',index=False)
    (DEST/'decision.json').write_text(json.dumps({int(r.stage):bool(r.qualified) for r in out.query("method=='joint' and rule=='all'").itertuples()},indent=2)+'\n')
    print(out.to_string(index=False),flush=True)


if __name__=='__main__':
    process()
