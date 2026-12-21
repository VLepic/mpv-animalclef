"""Test the fixed turtle cross-side rule on newly segmented, independently clustered panels."""
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments import turtle_cross_side_evaluation as old
from experiments.graphs import META, OUT
from experiments.turtle_cross_side_transfer import DEST, FULL, MIX, PRIOR
from experiments.turtle_same_day_body import panels
from experiments.turtle_scute_eval import BIG


def banks():
    with np.load(DEST/'vectors.npz') as data:
        ids=pd.Index(data['image_id'],name='image_id')
        vectors={name:normalize(data[name].astype(np.float32)) for name in ['frozen','historical','cross']}
    for name,file,key in [('body',OUT/'60_species_lora/turtle/vectors.npz','adapted'),('miew',OUT/'62_reference_gallery/turtle/miew.npz','vectors')]:
        with np.load(file) as data:
            pos=pd.Index(data['image_id']).get_indexer(ids)
            assert pos.min()>=0
            vectors[name]=normalize(data[key][pos].astype(np.float32))
    side=pd.read_csv(DEST/'side_probabilities.csv').set_index('image_id').loc[ids]
    return ids,vectors,side


def time_group(a,b):
    dates=np.unique(META.date.loc[list(a)+list(b)].to_numpy(dtype=str))
    if len(dates)==1:
        return 'one_day'
    if len(set(d[:4] for d in dates))>1:
        return 'multiple_years'
    return 'multiple_dates_one_year'


def evidence(panel,stage,method,proposals,base):
    groups=base.groupby(base).groups
    truth=META.identity.loc[base.index]
    assertions,links=[],[]
    for left,right,score in proposals:
        if score<=0:
            continue
        x,y=groups[left],groups[right]
        small,large=sorted([len(x),len(y)])
        timing=time_group(x,y)
        n=good=0
        for a,b in product(x,y):
            ta,tb=truth.at[a],truth.at[b]
            known=pd.notna(ta) and pd.notna(tb)
            n+=int(known)
            flag=bool(ta==tb) if known else None
            good+=int(flag is True)
            i,j=sorted([a,b])
            links.append(dict(panel=panel,stage=stage,method=method,one=left,two=right,a=i,b=j,known=known,
                              correct=flag,true_match=ta if flag else None,small=small,large=large,timing=timing))
        assertions.append(dict(panel=panel,stage=stage,method=method,one=left,two=right,score=score,small=small,large=large,timing=timing,
                               new_pairs=small*large,known=n,correct=good))
    return assertions,links


def analogues(new):
    old_rows=pd.read_csv(PRIOR/'changes.csv.gz')
    prior=panels()
    blocks=[]
    for panel in BIG:
        selected=old_rows.query("panel==@panel and method=='directed' and rule=='fixed_zero'")
        parent=prior[panel].after_season.astype(str)
        for (one,two),items in selected.groupby(['one','two']):
            x,y=parent.index[parent==str(one)],parent.index[parent==str(two)]
            assert len(x)*len(y)==len(items)
            small,large=sorted((len(x),len(y)))
            blocks.append(items[['a','b','correct','true_match']].assign(small=small,large=large,timing=time_group(x,y),panel=panel))
    before=pd.concat(blocks)
    fresh=new[(new.panel.isin(FULL))&(new.method=='directed')&(new.stage=='after_season')]
    held=pd.concat([before,fresh],ignore_index=True)
    assert not held.duplicated(['a','b']).any()
    test=new[(new.panel=='test')&(new.method=='directed')&(new.stage=='after_season')]
    rows=[]
    for (small,large,timing),g in test.groupby(['small','large','timing']):
        analogue=held[(held.small==small)&(held.large==large)&(held.timing==timing)]
        recent=analogue[analogue.panel.isin(FULL)]
        rows.append(dict(small=small,large=large,timing=timing,test_merges=g[['one','two']].drop_duplicates().shape[0],
                         test_pairs=len(g),held_pairs=len(analogue),held_correct=int(analogue.correct.sum()),animals=analogue.true_match.nunique(),
                         fresh_pairs=len(recent),fresh_correct=int(recent.correct.sum())))
    pd.DataFrame(rows).to_csv(DEST/'test_analogues.csv',index=False)


def main():
    clean,base_bank,base_side=old.inputs()
    meta,pop=old.sources()
    fit,frame=old.data_for(pop['fit'].index,clean,base_bank,base_side)
    i,j=np.triu_indices(len(fit),1)
    y=meta.identity.loc[fit].to_numpy()
    models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(frame[cols],y[i]==y[j]) for k,cols in old.FIELDS.items()}
    ids,vectors,side=banks()
    common=clean.intersection(ids)
    checks=[]
    for name in vectors:
        u=base_bank[name][clean.get_indexer(common)]
        v=vectors[name][ids.get_indexer(common)]
        sim=(u*v).sum(axis=1)
        assert sim.min()>.999
        checks.append(dict(model=name,overlap=len(common),min_cosine=sim.min()))
    max_error=np.abs(base_side.loc[common]-side.loc[common]).to_numpy().max()
    assert max_error<1e-5
    parents={k:pd.read_csv(DEST/k/'groups.csv',dtype=str).set_index('image_id') for k in [*FULL,*MIX]}
    for f in parents.values():
        f.index=f.index.astype(int)
    parents['test']=panels()['test']
    summaries,links,merges,drop=[],[],[],[]
    for panel,groups in parents.items():
        keys,features=old.data_for(groups.index,ids,vectors,side)
        t=META.identity.loc[groups.index].dropna()
        known_ids=t.index
        for stage in ['before_season','after_season']:
            base=groups[stage].astype(str)
            out=base.to_frame('before')
            for method,columns in old.FIELDS.items():
                points=old.proposals(keys,base,models[method].decision_function(features[columns]))
                pairs=[x for x in points if x[2]>0.]
                proposals,records=evidence(panel,stage,method,pairs,base)
                merges.extend(proposals)
                links.extend(records)
                pred=base.replace({b:a for a,b,s in pairs})
                out[method]=pred
                assert base.nunique()-pred.nunique()==len(pairs)
                known=sum(r['known'] for r in records)
                correct=sum(r['correct'] is True for r in records)
                row=dict(panel=panel,stage=stage,method=method,photos=len(base),usable=len(keys),changes=len(pairs),pairs=len(records),
                         known=known,correct=correct,animals=len(set(r['true_match'] for r in records if r['correct'] is True)))
                if len(t):
                    one=base.loc[known_ids].to_numpy()
                    two=pred.loc[known_ids].to_numpy()
                    truth=t.to_numpy()
                    delta=adjusted_rand_score(truth,two)-adjusted_rand_score(truth,one)
                    row.update(base_ari=adjusted_rand_score(truth,one),delta=delta,macro_delta=delta/4)
                    if method=='directed':
                        for animal in np.unique(truth):
                            use=truth!=animal
                            d=adjusted_rand_score(truth[use],two[use])-adjusted_rand_score(truth[use],one[use])
                            drop.append(dict(panel=panel,stage=stage,omitted=animal,delta=d))
                summaries.append(row)
                if panel=='test' and stage=='after_season':
                    old_pred=pd.read_csv(PRIOR/'test_predictions.csv',dtype=str).set_index('image_id')
                    old_pred.index=old_pred.index.astype(int)
                    assert adjusted_rand_score(old_pred[method+'_fixed_zero'].loc[pred.index],pred)==1
                    checks.append(dict(model='partition_'+method,overlap=len(base),differences=0))
            out.to_csv(DEST/f'{panel}_{stage}_predictions.csv')
    stats=pd.DataFrame(summaries)
    new=pd.DataFrame(links)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    new.to_csv(DEST/'changed_pairs.csv.gz',index=False)
    pd.DataFrame(merges).to_csv(DEST/'merges.csv',index=False)
    pd.DataFrame(drop).to_csv(DEST/'leave_one_out.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    analogues(new)
    test_links=new[(new.panel=='test')&(new.stage=='after_season')&(new.method=='directed')]
    observations=[]
    for panel in MIX:
        d=pd.read_csv(DEST/f'{panel}_after_season_predictions.csv').set_index('image_id')
        for r in test_links.itertuples():
            if r.a in d.index and r.b in d.index:
                observations.append(dict(panel=panel,a=r.a,b=r.b,before=d.before.at[r.a]==d.before.at[r.b],
                                         after=d.directed.at[r.a]==d.directed.at[r.b]))
    pd.DataFrame(observations).to_csv(DEST/'competition_contexts.csv',index=False)
    primary=stats[(stats.stage=='after_season')&(stats.method=='directed')].set_index('panel')
    fresh=new[(new.stage=='after_season')&(new.method=='directed')&(new.panel.isin(FULL))]
    assert not fresh.duplicated(['a','b']).any()
    passed=bool(primary.loc[list(FULL),'delta'].gt(0).all() and len(fresh) and fresh.correct.mean()>=.95 and fresh.true_match.nunique()>=3)
    (DEST/'decision.json').write_text(json.dumps({'passed_full_transfer':passed,'new_pairs':len(fresh),'correct':int(fresh.correct.sum()),
                                                 'confirmed_animals':fresh.true_match.nunique()},indent=2)+'\n')
    print(primary[['changes','pairs','known','correct','delta']].to_string(),flush=True)


if __name__=='__main__':
    main()
