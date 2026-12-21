"""Evaluate identification across turtle views and whole-cluster changes beyond season model 75."""
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments.graphs import OUT
from experiments.turtle_cross_side_heads import DEST, HIST, SIDES
from experiments.turtle_same_day_body import panels
from experiments.turtle_scute_data import sources
from experiments.turtle_scute_eval import BIG

BODY=['miew','miew_margin','body','body_margin']
HEAD=['historical','historical_margin']
CROSS=['cross','cross_margin']
FIELDS={'body':BODY,'historical':BODY+HEAD,'both':BODY+HEAD+CROSS,
        'directed':BODY+HEAD+CROSS+['opposite','same_side','specialist_opposite','historical_same']}
PRIMARY='directed'


def inputs():
    with np.load(HIST/'vectors.npz') as data:
        ids=pd.Index(data['image_id'],name='image_id')
        bank={k:normalize(data[v].astype(np.float32)) for k,v in [('frozen','frozen'),('historical','adapted')]}
    with np.load(DEST/'vectors.npz') as data:
        assert np.array_equal(data['image_id'],ids)
        bank['cross']=normalize(data['cross'])
    for k,path,field in [('body',OUT/'60_species_lora/turtle/vectors.npz','adapted'),('miew',OUT/'62_reference_gallery/turtle/miew.npz','vectors')]:
        with np.load(path) as a:
            loc=pd.Index(a['image_id']).get_indexer(ids)
            assert loc.min()>=0
            bank[k]=normalize(a[field][loc].astype(np.float32))
    side=pd.read_csv(DEST/'side_probabilities.csv').set_index('image_id').loc[ids]
    return ids,bank,side


def data_for(photos,ids,bank,side):
    keys=photos[photos.isin(ids)]
    pos=ids.get_indexer(keys)
    a,b=np.triu_indices(len(pos),1)
    pairs={}
    for name,v in bank.items():
        local=v[pos]@v[pos].T
        np.fill_diagonal(local,-np.inf)
        fifth=np.partition(local,-5,axis=1)[:,-5]
        pairs[name]=local[a,b]
        pairs[name+'_margin']=pairs[name]-np.maximum(fifth[a],fifth[b])
    left=side.left.loc[keys].to_numpy()
    right=side.right.loc[keys].to_numpy()
    pairs['opposite']=left[a]*right[b]+right[a]*left[b]
    pairs['same_side']=left[a]*left[b]+right[a]*right[b]
    pairs['specialist_opposite']=pairs['opposite']*(pairs['cross']-pairs['historical'])
    pairs['historical_same']=pairs['same_side']*pairs['historical']
    return keys,pd.DataFrame(pairs)


def rankings(panel,keys,frame,meta):
    a,b=np.triu_indices(len(keys),1)
    names=meta.identity.loc[keys].to_numpy()
    y=names[a]==names[b]
    side=meta.orientation.loc[keys].map(SIDES).fillna('?').to_numpy()
    lat=np.isin(side,['left','right'])
    dates=meta.date.loc[keys].to_numpy()
    records=[]
    for category,keep in [('all',np.ones(len(a),bool)),('opposite',lat[a]&lat[b]&(side[a]!=side[b])),
                          ('opposite_different_day',lat[a]&lat[b]&(side[a]!=side[b])&(dates[a]!=dates[b])),
                          ('same',lat[a]&lat[b]&(side[a]==side[b]))]:
        if not y[keep].any():
            continue
        qa,qb=a[keep],b[keep]
        eligible=y[keep]
        queries=np.unique(np.r_[qa[eligible],qb[eligible]])
        for method in ('frozen','historical','cross','miew','body'):
            values=frame[method].to_numpy()[keep]
            mat=np.full((len(keys),len(keys)),-np.inf)
            mat[qa,qb]=mat[qb,qa]=values
            hits=names[queries]==names[mat[queries].argmax(axis=1)]
            records.append(dict(panel=panel,view=category,method=method,photos=len(keys),pairs=len(qa),positives=eligible.sum(),
                                ap=average_precision_score(eligible,values),queries=len(queries),hits=hits.sum(),
                                identity_recall=pd.Series(hits).groupby(names[queries]).mean().mean()))
    return records


def proposals(keys,parent,scores):
    valid=parent[parent.index.isin(keys)]
    complete=valid.value_counts().eq(parent.value_counts())
    usable=valid[valid.isin(complete.index[complete])].sort_values(kind='stable')
    codes,names=pd.factorize(usable)
    starts=np.flatnonzero(np.r_[True,np.diff(codes)!=0])
    a,b=np.triu_indices(len(keys),1)
    logits=np.full((len(keys),len(keys)),-np.inf)
    logits[a,b]=logits[b,a]=scores
    pos=keys.get_indexer(usable.index)
    m=logits[np.ix_(pos,pos)]
    # For every photo find its best match in the other group, then protect the weakest member.
    each=np.maximum.reduceat(m,starts,axis=1)
    groups=np.minimum.reduceat(each,starts,axis=0)
    groups=np.minimum(groups,groups.T)
    np.fill_diagonal(groups,-np.inf)
    best=groups.argmax(axis=1)
    top=groups[np.arange(len(names)),best]
    second=np.partition(groups,-2,axis=1)[:,-2]
    strength=np.minimum.reduce([top,top-second,(top-second)[best]])
    return [(names[i],names[j],float(strength[i])) for i,j in enumerate(best) if j>i and best[j]==i]


def added(options,parent,truth):
    rows=[]
    members=parent.groupby(parent).groups
    for one,two,score in options:
        for i,j in product(members[one],members[two]):
            known=truth is not None
            correct=bool(truth.at[i]==truth.at[j]) if known else None
            rows.append(dict(one=one,two=two,score=score,a=min(i,j),b=max(i,j),correct=correct,
                             true_match=truth.at[i] if correct else None))
    return pd.DataFrame(rows,columns=['one','two','score','a','b','correct','true_match'])


def threshold(frame):
    for score in sorted(s for s in frame.score.unique() if s>0):
        use=frame[frame.score>=score]
        if use.correct.mean()>=.95 and use.true_match.nunique()>=3:
            return float(score)
    return np.inf


def main():
    ids,vectors,side=inputs()
    meta,pop=sources()
    parents={k:g.after_season.astype(str) for k,g in panels().items()}
    assert set(BIG)<=set(parents) and all(len(parents[k])==500 for k in BIG)
    fit_ids,fit=data_for(pop['fit'].index,ids,vectors,side)
    a,b=np.triu_indices(len(fit_ids),1)
    y=meta.identity.loc[fit_ids].to_numpy()
    target=y[a]==y[b]
    models={n:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(fit[c],target) for n,c in FIELDS.items()}
    roles=pd.read_csv(HIST/'photo_roles.csv')
    fitted=set(roles.loc[roles.role.isin(['gallery','epoch']),'identity'])|set(y)|set(meta.identity.loc[parents['cal'].index])
    checks,quality,results,changes,cutoffs=[],[],[],[],{}
    for panel in ['cal',*[k for k in parents if k!='cal']]:
        parent=parents[panel]
        keys,frame=data_for(parent.index,ids,vectors,side)
        t=None if panel=='test' else meta.identity.loc[parent.index]
        names=set(t.dropna()) if t is not None else set()
        checks.append(dict(panel=panel,photos=len(parent),heads=len(keys),overlap_animals=len(names&fitted)))
        if panel in BIG or panel in ('common','half_a','half_b'):
            assert not (names&fitted)
        if t is not None:
            quality.extend(rankings(panel,keys,frame,meta))
        out=parent.to_frame('parent75')
        for method,columns in FIELDS.items():
            items=proposals(keys,parent,models[method].decision_function(frame[columns]))
            all_links=added(items,parent,t)
            if panel=='cal':
                cutoffs[method]=threshold(all_links)
                all_links.to_csv(DEST/f'calibration_{method}.csv', index=False)
            for rule,cut in [('calibrated',cutoffs[method]),('fixed_zero',0.)]:
                keep=all_links[(all_links.score>=cut)&(all_links.score>0)].copy()
                groups=keep[['one','two']].drop_duplicates()
                pred=parent.replace(dict(zip(groups.two,groups.one,strict=True)))
                assert pred.nunique()==parent.nunique()-len(groups)
                out[method+'_'+rule]=pred
                if len(keep):
                    changes.append(keep.assign(panel=panel,method=method,rule=rule))
                row=dict(panel=panel,method=method,rule=rule,threshold=cut,merges=len(groups),pairs=len(keep))
                if t is not None:
                    delta=adjusted_rand_score(t,pred)-adjusted_rand_score(t,parent)
                    row.update(correct=int(keep.correct.sum()),animals=keep.true_match.nunique(),delta=delta,macro_delta=delta/4)
                results.append(row)
        out.to_csv(DEST/f'{panel}_predictions.csv')
        print(panel,len(keys),flush=True)
    stats=pd.DataFrame(results)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'coverage.csv',index=False)
    pd.DataFrame(quality).to_csv(DEST/'retrieval.csv',index=False)
    all_links=pd.concat(changes,ignore_index=True) if changes else pd.DataFrame(columns=['panel','method','rule','a','b','correct'])
    all_links.to_csv(DEST/'changes.csv.gz',index=False)
    summary=[]
    for (method,rule),group in stats.groupby(['method','rule']):
        d=group.set_index('panel')
        sel=all_links[all_links.panel.isin(BIG)&(all_links.method==method)&(all_links.rule==rule)].drop_duplicates(['a','b'])
        summary.append(dict(method=method,rule=rule,held_pairs=len(sel),held_correct=int(sel.correct.sum()),held_animals=sel.true_match.nunique() if len(sel) else 0,
                            mean_ari=d.loc[BIG,'delta'].mean(),min_ari=d.loc[BIG,'delta'].min(),test_added=int(d.at['test','pairs'])))
    summary=pd.DataFrame(summary)
    summary.to_csv(DEST/'summary.csv',index=False)
    primary=summary[summary.rule.eq('calibrated')].set_index('method')
    row=primary.loc[PRIMARY]
    qualifies=row.test_added>0 and row.held_correct>primary.at['historical','held_correct'] and row.held_correct>=.95*row.held_pairs and row.mean_ari>0 and row.min_ari>=0
    (DEST/'decision.json').write_text(json.dumps({'qualified_for_transfer_check':bool(qualifies)},indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
