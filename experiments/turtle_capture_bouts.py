"""Reproduce the full turtle parent on fresh photos sampled by capture day."""
import json

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from experiments import graphs, turtle_gallery_patches as patches
from experiments import turtle_shadow_eval as seasons, turtle_shadow_parent as parent
from experiments.turtle_historical_identity import DEST as HISTORICAL
from experiments.turtle_parent import evaluate

DEST = graphs.OUT/'95_turtle_capture_bouts'
ROLE = 'bouts'


def sample(meta):
    history = pd.read_csv(HISTORICAL/'members.csv')
    fit = history.role.isin(['fit','cal'])
    old_animals = meta.loc[history.loc[fit,'image_id']].identity.unique()
    old = set(history.image_id)
    for role in ('train','tune','holdout'):
        old.update(pd.read_csv(parent.PANELS/role/'images.csv').image_id)
    pool = meta[meta.year.between(2019,2022) & meta.split.eq('train') & meta.role.ne('gallery') &
                ~meta.index.isin(old) & ~meta.identity.isin(old_animals)]
    capacities = pool.groupby(['date','identity']).size().clip(upper=5).groupby('date').sum()
    requested = meta[meta.split.eq('test')].groupby('date').size().to_numpy()
    rng = np.random.default_rng(95)
    available = capacities.to_numpy()
    # Prefer dates that can supply their quota, then the closest capacity.
    diff = available[None,:] - requested[:,None]
    cost = 1000*np.maximum(-diff,0) + abs(diff) + rng.random(diff.shape)*.1
    _,columns = linear_sum_assignment(cost)
    if available[columns].sum() < requested.sum():
        # A close match for every small quota may leave too few photographs
        # overall. Reassign the same quotas among the 36 highest-capacity days.
        eligible = np.argsort(-available,kind='stable')[:len(requested)]
        if available[eligible].sum() < requested.sum():
            raise ValueError('Insufficient photos on the available capture days')
        _,order = linear_sum_assignment(cost[:,eligible])
        columns = eligible[order]
    dates = capacities.index[columns]
    counts = np.minimum(requested,available[columns])
    while counts.sum()<500:
        possible = np.flatnonzero(counts<available[columns])
        deficit = counts[possible]-requested[possible]
        counts[rng.choice(possible[deficit==deficit.min()])] += 1
    selected = []
    for date,cap in zip(dates,counts,strict=True):
        batches = [rng.permutation(batch.index)[:5] for _,batch in pool[pool.date.eq(date)].groupby('identity')]
        pieces = [batches[i] for i in rng.permutation(len(batches))]
        selected.extend(np.concatenate(pieces)[:cap])
    frame = meta.loc[sorted(selected)].copy()
    assert len(frame)==500 and frame.index.is_unique and frame.date.nunique()==36
    assert set(frame.identity).isdisjoint(old_animals) and set(frame.index).isdisjoint(old)
    assert frame.groupby(['date','identity']).size().max()<=5
    frame[['identity','date','year']].to_csv(DEST/'photos.csv')
    pd.DataFrame({'date':dates,'requested':requested,'actual':counts,'capacity':available[columns]}).to_csv(
        DEST/'dates.csv',index=False)
    rows = frame.reset_index()
    rows.image_id = rows.image_id.astype(str)
    rows['orientation'] = ''
    return rows


def make_parent(meta,rows,destination=DEST,role=ROLE):
    ids = pd.Index(rows.image_id.astype(int),name='image_id')
    seasons.prepare((destination,{role:ids}))
    parent.prepare({role:rows},destination)
    _,_,views = parent.splits()
    gallery = views[parent.TURTLE]['gallery']
    calibration = parent.fit_calibrations(parent.TURTLE,gallery,
        parent.LocalEvidence(parent.TURTLE,'gallery',parent.calibration_rows(gallery),512))
    stages = parent.hsu(rows,role,calibration,source=destination)
    stages.to_csv(destination/'hsu.csv',index=False)
    scores = parent.body_scores(rows,role,source=destination)
    scores.to_csv(destination/'body_scores.csv',index=False)
    stages = parent.finalize(rows,stages,scores).set_index('image_id')
    stages.index = stages.index.astype(int)
    stages = stages.loc[ids]
    stages.to_csv(destination/'parent.csv')
    base = stages.base.astype(str)
    with np.load(destination/(role+'_season.npz')) as data:
        assert np.array_equal(data['image_id'],ids)
        updated,merges = seasons.combine(base,data['image'],data['calendar'],data['prob'],True)
    merges.to_csv(destination/'season_merges.csv',index=False)
    pd.DataFrame({'base':base,'independent':updated}).to_csv(destination/'groups.csv')
    pd.DataFrame([evaluate(role,0,base,updated,meta.loc[ids].identity)]).to_csv(destination/'season_evaluation.csv',index=False)
    return updated


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(2)
    meta,banks,_ = patches.sources()
    rows = sample(meta)
    if (DEST/'groups.csv').exists():
        base = pd.read_csv(DEST/'groups.csv',dtype={'independent':str}).set_index('image_id').independent
        assert np.array_equal(base.index,rows.image_id.astype(int))
    else:
        base = make_parent(meta,rows)
    if not (DEST/'local_scores.csv.gz').exists():
        members = pd.DataFrame({'role':ROLE,'cutoff':int(meta.loc[base.index].year.min()),'image_id':base.index})
        candidates = patches.shortlist(meta,banks,members,{ROLE:base})
        candidates.to_csv(DEST/'shortlist.csv.gz',index=False)
        pairs = candidates[['image_id','reference']].drop_duplicates(ignore_index=True)
        patches.match(pairs,DEST).to_csv(DEST/'local_scores.csv.gz',index=False)
    rules = json.loads((patches.DEST/'rules.json').read_text())
    patches.report(meta,{ROLE:base},DEST,rules)


if __name__ == '__main__':
    main()
