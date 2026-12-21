"""Verify small cross-year cuts on unused photos and disjoint identity halves."""
import hashlib

import cv2
import numpy as np
import pandas as pd
import torch

from experiments import graphs, turtle_capture_bouts as bouts, turtle_cross_year_split as cross
from experiments.turtle_parent import evaluate

DEST = graphs.OUT/'97_turtle_small_cross_year'


def panels(meta):
    history = pd.read_csv(bouts.HISTORICAL/'members.csv')
    old_animals = meta.loc[history.loc[history.role.isin(['fit','cal']),'image_id']].identity.unique()
    old = set(history.image_id) | set(pd.read_csv(bouts.DEST/'photos.csv').image_id)
    for role in ('train','tune','holdout'):
        old.update(pd.read_csv(bouts.parent.PANELS/role/'images.csv').image_id)
    pool = meta[meta.year.between(2019,2022) & meta.split.eq('train') & meta.role.ne('gallery') &
                ~meta.index.isin(old) & ~meta.identity.isin(old_animals)]
    assert len(pool)==535 and pool.identity.nunique()==71
    rng = np.random.default_rng(97)
    full = pool.loc[sorted(rng.choice(pool.index,500,replace=False))].copy()
    sizes = full.identity.value_counts()
    animals = rng.permutation(sizes.index).tolist()
    buckets = [[],[]]
    counts = [0,0]
    for animal in sorted(animals,key=lambda name:-sizes[name]):
        index = int(np.argmin(counts))
        buckets[index].append(animal)
        counts[index] += int(sizes[animal])
    assert set(buckets[0]).isdisjoint(buckets[1]) and sum(counts)==500
    full['half'] = np.where(full.identity.isin(buckets[0]),'half_a','half_b')
    full[['identity','date','year','half']].to_csv(DEST/'photos.csv')
    return {'full':full,'half_a':full[full.half.eq('half_a')],'half_b':full[full.half.eq('half_b')]}


def small(base,meta,decisions):
    pred = base.copy()
    for row in decisions:
        if row['image_calendar'] and min(row['first_images'],row['second_images'])==1 and max(row['first_images'],row['second_images'])<=3:
            year = row['first_year'] if row['first_images']<row['second_images'] else row['second_year']
            mask = base.eq(row['group']) & meta.loc[base.index].year.eq(year)
            pred.loc[mask] = f"{row['group']}_rok97_{year}"
    return pred


def audit(role,base,pred,meta):
    truth = None if role=='test' else meta.loc[base.index].identity
    stats = evaluate(role,0,base,pred,truth)
    old,new = base.to_numpy(),pred.to_numpy()
    a,b = np.triu_indices(len(old),1)
    cut = (old[a]==old[b]) & (new[a]!=new[b])
    assert stats['added']==0
    rows = pd.DataFrame({'image_a':base.index.to_numpy()[a[cut]],'image_b':base.index.to_numpy()[b[cut]],'group':old[a[cut]]})
    if truth is not None:
        y = truth.to_numpy()
        rows['wrong_before'] = y[a[cut]]!=y[b[cut]]
    return stats,rows.assign(role=role)


def export_reserve():
    from experiments.competition_graph import export

    scores = pd.read_csv(DEST/'evaluation.csv')
    small_scores = scores[scores.method.eq('small')].set_index('era')
    for role in ('2019_20','2021_22','sparse','common','bouts','full','half_a','half_b'):
        row = small_scores.loc[role]
        if row.wrong_removed != row.removed:
            return
    supported = small_scores.loc[['2019_20','2021_22','sparse','bouts','full']]
    if supported.removed.gt(0).sum() < 2 or supported.beneficiaries.max() < 2:
        return
    parent = graphs.OUT/'75_turtle_unseen_seasons'/'zelvy_slouceni_podle_vzhledu_a_data.csv'
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == '4109255e8698488e728896a8c8b505450560a53254cd91a6f624ad22fa173737'
    target = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
    parent_labels = pd.read_csv(parent).set_index('image_id').loc[target.index,'cluster']
    assert parent_labels.equals(target.before)
    if small_scores.loc['test','removed'] > 0:
        export(parent,{'SeaTurtleID2022':target.small},DEST,
               filename='zelvy_oddeleni_malych_skupin_mezi_roky.csv')


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(2)
    meta,banks,_ = cross.sources()
    results = []
    pairs = []
    prior = pd.read_csv(cross.DEST/'decisions.csv',dtype={'group':str})
    for role in ('2019_20','2021_22','sparse','common','bouts','test'):
        source = pd.read_csv(cross.DEST/(role+'_predictions.csv'),dtype=str).set_index('image_id')
        source.index = source.index.astype(int)
        base = source.before
        cuts = prior[prior.role.eq(role)].to_dict('records')
        pred = small(base,meta,cuts)
        stats,changes = audit(role,base,pred,meta)
        pd.DataFrame({'before':base,'small':pred}).to_csv(DEST/(role+'_predictions.csv'))
        results.append(dict(method='small',**stats))
        pairs.append(changes)
    for role,frame in panels(meta).items():
        folder = DEST/role
        folder.mkdir(exist_ok=True)
        rows = frame.reset_index()
        rows.image_id = rows.image_id.astype(str)
        rows['orientation'] = ''
        if (folder/'groups.csv').exists():
            groups = pd.read_csv(folder/'groups.csv',dtype={'independent':str}).set_index('image_id')
            assert np.array_equal(groups.index,frame.index)
            base = groups.independent
        else:
            base = bouts.make_parent(meta,rows,folder,role)
        hardnet = pd.read_csv(folder/'parent.csv').set_index('image_id').loc[base.index,'hardnet2'].to_numpy()
        with np.load(folder/(role+'_season.npz')) as data:
            assert np.array_equal(base.index,data['image_id'])
            decisions,stats = cross.compare_role(role,base,meta,banks,hardnet,data['image'],data['calendar'],folder)
        pd.DataFrame(decisions).to_csv(folder/'decisions.csv',index=False)
        results.extend(stats)
        pred = small(base,meta,decisions)
        stats,changes = audit(role,base,pred,meta)
        pd.DataFrame({'before':base,'small':pred}).to_csv(DEST/(role+'_predictions.csv'))
        results.append(dict(method='small',**stats))
        pairs.append(changes)
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(DEST/'removed_pairs.csv',index=False)
    export_reserve()


if __name__ == '__main__':
    main()
