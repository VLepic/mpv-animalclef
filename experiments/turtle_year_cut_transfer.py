"""Check previously selected cross-year turtle cuts on new natural and mixed groups."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import turtle_seasons as seasons
from experiments.graphs import META, OUT
from experiments.turtle_cross_side_transfer import DEST as FRESH, FULL, MIX
from experiments.turtle_historical_identity import SEASONS
from experiments.turtle_same_day_body import panels
from experiments.turtle_shadow_eval import combine
from experiments.salamander_full_parent import disagreements

DEST=OUT/'171_turtle_year_cut_transfer'
ARCHIVE=OUT/'97_turtle_small_cross_year'


def refine(base,hard,visual,calendar,require_all):
    years=pd.to_datetime(META.date.loc[base.index]).dt.year
    pred=base.copy()
    changes=[]
    for group,indices in base.groupby(base).groups.items():
        labels=years.loc[indices]
        counts=labels.value_counts().sort_index()
        if len(counts)!=2 or counts.min()!=1 or counts.max()>3:
            continue
        a,b=[indices[labels.eq(yy)] for yy in counts.index]
        states=(hard,visual,calendar) if require_all else (hard,)
        if any(set(arr.loc[a])&set(arr.loc[b]) for arr in states):
            continue
        picked=a if len(a)<len(b) else b
        pred.loc[picked]=f'{group}_separated_{years.at[picked[0]]}'
        for i in a:
            for j in b:
                yy=META.identity.loc[[i,j]]
                known=yy.notna().all()
                x,z=sorted((i,j))
                changes.append(dict(group=group,a=x,b=z,known=known,correct=bool(yy.iloc[0]!=yy.iloc[1]) if known else None,
                                    left_animal=META.identity.at[x],right_animal=META.identity.at[z]))
    return pred,changes


def report(role,groups,hard,visual,calendar,reference=None):
    rows,changes,checks=[],[],[]
    truth=META.identity.loc[groups.index].dropna()
    for stage in groups:
        base=groups[stage].astype(str)
        frame=base.to_frame('before')
        for method in ('all','hardnet'):
            pred,links=refine(base,hard,visual,calendar,method=='all')
            frame[method]=pred
            if reference is not None and method=='all' and stage=='after_season':
                diff=disagreements(pred.to_numpy(),reference.loc[pred.index].to_numpy())
                assert diff==0,(role,diff)
                checks.append(dict(panel=role,method='97',differences=diff))
            row=dict(panel=role,stage=stage,method=method,photos=len(base),known_photos=len(truth),cut_groups=pred.nunique()-base.nunique(),
                     removed=len(links),known=sum(r['known'] for r in links),correct=sum(r['correct'] is True for r in links))
            if len(truth):
                row['delta']=adjusted_rand_score(truth,pred.loc[truth.index])-adjusted_rand_score(truth,base.loc[truth.index])
                row['macro_delta']=row['delta']/4
            rows.append(row)
            changes.extend(dict(**r,panel=role,stage=stage,method=method) for r in links)
        frame.to_csv(DEST/f'{role}_{stage}_predictions.csv')
    return rows,changes,checks


def archived():
    groups=panels()
    for role in ('test','half_a','half_b'):
        if role=='test':
            folder=SEASONS
            parent_path=folder/'test_parent.csv'
        else:
            folder=ARCHIVE/role
            parent_path=folder/'parent.csv'
        base=groups[role]
        hard=pd.read_csv(parent_path).set_index('image_id').loc[base.index,'hardnet2']
        with np.load(folder/f'{role}_season.npz') as data:
            pos=pd.Index(data['image_id'].astype(int)).get_indexer(base.index)
            assert pos.min()>=0
            visual=pd.Series(data['image'][pos],index=base.index)
            calendar=pd.Series(data['calendar'][pos],index=base.index)
        ref=pd.read_csv(ARCHIVE/f'{role}_predictions.csv').set_index('image_id').small
        yield report(role,base,hard,visual,calendar,ref)


def dataset(folder,names,meta,banks):
    training=pd.read_csv(folder/'season_development.csv')
    fits=[pd.Index(g.image_id) for _,g in training[training.stage=='fit'].groupby('trial')]
    assert len(fits)==4
    models=seasons.fit_models(meta,banks,fits)
    cuts=json.loads((folder/'season_thresholds.json').read_text())
    for name in names:
        groups=pd.read_csv(folder/name/'groups.csv',dtype=str).set_index('image_id')
        groups.index=groups.index.astype(int)
        idx=groups.index
        assert set(meta.loc[training.image_id,'identity'].dropna()).isdisjoint(meta.identity.loc[idx].dropna())
        hard=pd.read_csv(folder/name/'parent.csv').set_index('image_id').loc[idx,'hardnet2']
        _,body,time=seasons.features(meta,banks,idx)
        probs=[seasons.sim_matrix(model.predict_proba(x)[:,1],len(idx)) for x,model in zip([body,time],models,strict=True)]
        visual,calendar=[seasons.labels(seasons.tree(s),cuts[m]) for s,m in zip(probs,['image','calendar'],strict=True)]
        reproduced,_=combine(groups.before_season,visual,calendar,probs[1],True)
        diff=disagreements(np.asarray(reproduced),groups.after_season.to_numpy())
        assert diff==0,(name,diff)
        scores,changes,checks=report(name,groups,hard,pd.Series(visual,index=idx),pd.Series(calendar,index=idx))
        yield scores,changes,checks+[dict(panel=name,method='75',differences=diff)]
        print(name,flush=True)


def run(part):
    records,links,checks=[],[],[]
    meta,banks=seasons.load()
    if part=='archive':
        results=list(archived())
        for folder,names in [(OUT/'124_turtle_reciprocal_body',['years_2015_16','years_2016_17']),
                             (OUT/'125_turtle_same_day_body',['fresh_days','other_animals'])]:
            results.extend(dataset(folder,names,meta,banks))
    else:
        results=list(dataset(FRESH,[*FULL,*MIX],meta,banks))
    for a,b,c in results:
        records.extend(a)
        links.extend(b)
        checks.extend(c)
    pd.DataFrame(records).to_csv(DEST/f'{part}_evaluation.csv',index=False)
    pd.DataFrame(links,columns=['group','a','b','known','correct','left_animal','right_animal','panel','stage','method']).to_csv(
        DEST/f'{part}_pairs.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/f'{part}_reproduction.csv',index=False)


def summary():
    stats=pd.concat([pd.read_csv(DEST/f'{n}_evaluation.csv') for n in ('archive','extra')])
    pairs=pd.concat([pd.read_csv(DEST/f'{n}_pairs.csv') for n in ('archive','extra')])
    complete=['years_2015_16','years_2016_17','fresh_days','other_animals',*FULL]
    rows=[]
    for (stage,method),group in pairs.groupby(['stage','method']):
        group=group[group.known & group.panel.isin(complete)]
        unique=group.drop_duplicates(['a','b'])
        sets={tuple(sorted(indices[['a','b']].itertuples(index=False,name=None))) for _,indices in group.groupby(['panel','group'])}
        panel=stats[(stats.stage==stage)&(stats.method==method)&stats.panel.isin(complete)]
        ok=bool(len(sets)>1 and len(unique) and unique.correct.mean()>=.95 and panel.delta.ge(0).all())
        rows.append(dict(stage=stage,method=method,new_groups=len(sets),unique=len(unique),correct=int(unique.correct.sum()),min_delta=panel.delta.min(),passes=ok))
    df=pd.DataFrame(rows)
    df.to_csv(DEST/'summary.csv',index=False)
    main=df[df.method=='all'].set_index('stage')
    (DEST/'decision.json').write_text(json.dumps({key:bool(main.at[key,'passes']) for key in main.index},indent=2)+'\n')
    obs=[]
    for stage in ('before_season','after_season'):
        test=pairs[(pairs.stage==stage)&(pairs.method=='all')&(pairs.panel=='test')]
        for name in MIX:
            f=pd.read_csv(DEST/f'{name}_{stage}_predictions.csv').set_index('image_id')
            for r in test.itertuples():
                if r.a in f.index and r.b in f.index:
                    obs.append(dict(stage=stage,panel=name,a=r.a,b=r.b,before_same=f.before.at[r.a]==f.before.at[r.b],after_same=f['all'].at[r.a]==f['all'].at[r.b]))
    pd.DataFrame(obs).to_csv(DEST/'competition_contexts.csv',index=False)
    print(df.to_string(index=False),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['archive','extra','summary'])
    stage=args.parse_args().stage
    with threadpool_limits(limits=4,user_api='blas'):
        summary() if stage=='summary' else run(stage)
