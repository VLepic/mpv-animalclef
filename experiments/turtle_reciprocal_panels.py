"""Rebuild two 500-photo turtle baselines matching the competition's year/day profile."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import turtle_seasons as seasons
from experiments import turtle_shadow_parent as parent
from experiments.graphs import OUT
from experiments.turtle_scute_data import sources
from experiments.turtle_shadow_eval import combine

DEST = OUT/'124_turtle_reciprocal_body'
NEW = ('years_2015_16','years_2016_17')


def year_sample(available,profile,rng):
    sizes = available.groupby('date').size()
    demand = np.sort(profile.to_numpy(dtype=int))[::-1]
    capacity = sizes.to_numpy()
    deficit = demand[:,None]-capacity
    cost = 1000*np.maximum(deficit,0)+np.abs(deficit)+rng.random(deficit.shape)*.1
    assert len(capacity)>=len(demand)
    _,columns = linear_sum_assignment(cost)
    if capacity[columns].sum()<demand.sum():
        largest = np.argsort(-capacity,kind='stable')[:len(demand)]
        _,order = linear_sum_assignment(cost[:,largest])
        columns = largest[order]
    caps = capacity[columns]
    assert caps.sum()>=demand.sum()
    quota = np.minimum(demand,caps)
    while quota.sum()<demand.sum():
        spare = np.flatnonzero(quota<caps)
        err = quota[spare]-demand[spare]
        quota[rng.choice(spare[err==err.min()])] += 1
    picked = []
    for day,n in zip(sizes.index[columns],quota,strict=True):
        picked.extend(rng.choice(available.index[available.date.eq(day)],int(n),replace=False))
    return picked


def plan(meta):
    _,previous = sources()
    devnames = set(meta.identity.loc[previous['fit'].index.union(previous['cal'].index)])
    exclude = set().union(*(set(v.index) for v in previous.values()))
    sample = meta[meta.split.eq('train') & meta.role.ne('gallery') & ~meta.identity.isin(devnames) & ~meta.index.isin(exclude)]
    profile = meta[meta.split.eq('test')].groupby(['year','date']).size()
    result = {}
    rng = np.random.default_rng(124)
    traces = []
    for role,first in zip(NEW,(2015,2016),strict=True):
        picks = []
        for offset in (0,1):
            part = sample[sample.year.eq(first+offset) & ~sample.index.isin(exclude)]
            reference = profile.loc[2023+offset]
            take = year_sample(part,reference,rng)
            exclude.update(take)
            picks.extend(take)
            selected = meta.loc[take].groupby('date').size()
            assert len(selected)==len(reference) and sum(selected)==sum(reference)
            traces.extend(dict(role=role,year=first+offset,rank=i+1,images=int(a),target=int(b))
                          for i,(a,b) in enumerate(zip(sorted(selected),sorted(reference),strict=True)))
        ids = pd.Index(sorted(picks),name='image_id')
        assert len(ids)==500 and ids.is_unique
        result[role] = ids
    assert result[NEW[0]].intersection(result[NEW[1]]).empty
    pd.concat([meta.loc[ids,['identity','date','year','role']].assign(panel=role) for role,ids in result.items()]).to_csv(DEST/'photos.csv')
    pd.DataFrame(traces).to_csv(DEST/'daily_profile.csv',index=False)
    return result


def season_models(meta,banks,panels,destination):
    excluded = set(meta.identity.loc[pd.Index(np.concatenate(list(panels.values())))])
    donors = meta[meta.split.eq('train') & ~meta.identity.isin(excluded)]
    profile = meta[meta.split.eq('test')].groupby('date').size().to_numpy()
    trials = {role:[seasons.sample(donors,lo,hi,profile,start+i) for i in range(4)]
              for role,lo,hi,start in [('fit',2010,2016,71000),('tune',2017,2018,71100)]}
    pd.concat([pd.DataFrame({'image_id':ids,'stage':role,'trial':i}) for role,runs in trials.items()
               for i,ids in enumerate(runs)]).to_csv(destination/'season_development.csv',index=False)
    models = seasons.fit_models(meta,banks,trials['fit'])
    records = []
    for trial,ids in enumerate(trials['tune']):
        _,body,time = seasons.features(meta,banks,ids)
        for method,x,model in zip(('image','calendar'),(body,time),models,strict=True):
            tree = seasons.tree(seasons.sim_matrix(model.predict_proba(x)[:,1],len(ids)))
            for cut in np.arange(.05,.99,.025):
                pred = seasons.labels(tree,cut)
                records.append(dict(trial=trial,method=method,cut=cut,ari=adjusted_rand_score(meta.identity.loc[ids],pred)))
    scores = pd.DataFrame(records)
    scores.to_csv(destination/'season_tuning.csv',index=False)
    cuts = {}
    for name,g in scores.groupby('method'):
        values = g.groupby('cut').ari.mean()
        cuts[name] = float(values[values>=values.max()-.001].index.max())
    (destination/'season_thresholds.json').write_text(json.dumps(cuts,indent=2)+'\n')
    return models,cuts


def rebuild(meta,banks,panels,destination):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(2)
    models,cuts = season_models(meta,banks,panels,destination)
    _,_,views = parent.splits()
    gallery = views[parent.TURTLE]['gallery']
    calibration = parent.fit_calibrations(parent.TURTLE,gallery,parent.LocalEvidence(parent.TURTLE,'gallery',parent.calibration_rows(gallery),512))
    for role,ids in panels.items():
        folder = destination/role
        folder.mkdir(exist_ok=True)
        rows = meta.loc[ids].reset_index()
        rows.image_id = rows.image_id.astype(str)
        rows['orientation'] = ''
        parent.prepare({role:rows},folder)
        hsu = parent.hsu(rows,role,calibration,source=folder)
        hsu.to_csv(folder/'hsu.csv',index=False)
        local = parent.body_scores(rows,role,source=folder)
        local.to_csv(folder/'hardnet.csv',index=False)
        stages = parent.finalize(rows,hsu,local).set_index('image_id')
        stages.index = stages.index.astype(int)
        stages.to_csv(folder/'parent.csv')
        base = stages.loc[ids,'base'].astype(str)
        _,body,time = seasons.features(meta,banks,ids)
        visual,calendar = [seasons.sim_matrix(model.predict_proba(x)[:,1],len(ids)) for x,model in zip((body,time),models,strict=True)]
        new,merges = combine(base,seasons.labels(seasons.tree(visual),cuts['image']),
                             seasons.labels(seasons.tree(calendar),cuts['calendar']),calendar,True)
        pd.DataFrame({'before_season':base,'after_season':new}).to_csv(folder/'groups.csv')
        merges.to_csv(folder/'season_merges.csv',index=False)
        print(role,len(set(base)),len(set(new)),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        meta,banks = seasons.load()
        rebuild(meta,banks,plan(meta),DEST)
