"""Resample reference identities while keeping the query population and matcher fixed."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_expanded_density as original
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_gallery_panels import density

DEST = OUT/'107_salamander_density_repeats'
ROLES = ('panel0','panel1','holdout','full','unseen','test')
SEEDS = (105,10701,10702,10703,10704)
SIDES = ('first','second')


def create():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    train = rows[rows.split.eq('train')]
    models, evidence = original.bank(rows)
    _, _, split_views = splits()
    gallery = split_views[SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER, gallery, LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    archived = pd.read_csv(original.DEST/'distractors.csv.gz')
    inputs = []
    with TemporaryDirectory() as work:
        for role in ROLES:
            source = pd.read_csv(original.DEST/f'{role}_expanded.csv', dtype=str).set_index('image_id')
            keys = source.index.astype(int)
            assert keys.is_monotonic_increasing and keys.is_unique
            old = archived[archived.role.eq(role)]
            pool = train if role=='test' else train[~train.identity.isin(rows.loc[keys].identity)]
            anchored = original.AnchoredCounts(evidence, rows, role)
            for seed in SEEDS:
                tag = f'{role}_{seed}'
                path = DEST/f'{tag}.csv'
                banks = original.distractors(pool,seed)
                for side in SIDES:
                    extra = banks[side]
                    assert len(extra)==300 and not len(keys.intersection(extra))
                    inputs.append(pd.DataFrame(dict(role=role,seed=seed,side=side,image_id=extra)))
                if seed==105:
                    for side in (*SIDES,'all'):
                        assert set(banks[side])==set(old.loc[old.enlargement.eq(side),'extra_image_id'])
                    continue
                if path.exists():
                    stored = pd.read_csv(path).set_index('image_id')
                    assert stored.index.equals(keys) and list(stored)==list(SIDES)
                    continue
                frame = pd.DataFrame(index=keys)
                for side in SIDES:
                    ids = keys.union(banks[side]).sort_values()
                    groups = density('repeat',ids,rows,models,anchored,cal,Path(work))
                    frame[side] = groups.loc[keys]
                temp = path.with_suffix('.partial.csv')
                frame.to_csv(temp)
                temp.replace(path)
                print(tag, 'done', flush=True)
            atomic_npz(evidence.path, counts=evidence.cache)
    pd.concat(inputs,ignore_index=True).to_csv(DEST/'draws.csv.gz',index=False)


def read_groups(role):
    source = pd.read_csv(original.DEST/f'{role}_expanded.csv',dtype=str).set_index('image_id')
    source.index = source.index.astype(int)
    runs = {105:source[list(SIDES)]}
    for seed in SEEDS[1:]:
        tmp = pd.read_csv(DEST/f'{role}_{seed}.csv',dtype=str).set_index('image_id')
        tmp.index = tmp.index.astype(int)
        assert tmp.index.equals(source.index)
        runs[seed] = tmp
    return source, runs


def eligible_groups(source, low, high):
    sizes = source.density.value_counts()
    for name, members in source.groupby('before').groups.items():
        if not low<=len(members)<=high:
            continue
        density_ids = source.density.loc[members]
        if density_ids.nunique()!=1 or sizes.at[density_ids.iloc[0]]!=len(members):
            continue
        if META.orientation.loc[members].eq('top').all():
            yield name, members


def together(labels):
    values = np.asarray(labels)
    return values[:,None]==values


def components(matrix):
    return connected_components(matrix,directed=False)[1]


def assign(pred, members, original_name, parts, suffix):
    largest = np.bincount(parts).argmax()
    pred.loc[members] = [original_name if i==largest else f'{original_name}_{suffix}_{i}' for i in parts]


def measure(role, before, pred):
    for domain in ('all', 'unseen') if role!='test' else ('all',):
        take = before.index if domain=='all' else before.index[~META.known_in_gallery.loc[before.index]]
        old, new = before.loc[take], pred.loc[take]
        y = None if role=='test' else META.identity.loc[take].to_numpy(dtype=str)
        stats = audit(old.to_numpy(),new.to_numpy(),y)
        assert stats['added']==0
        if y is not None:
            stats['base_ari'] = adjusted_rand_score(y,old)
            stats['delta'] = stats['ari']-stats['base_ari']
        yield dict(role=role,domain=domain,images=len(take),
                   changed_groups=int(new.groupby(old).nunique().gt(1).sum()),**stats)


def assess():
    rows, spots, _ = load()
    reports, trace, removed = [], [], []
    for role in ROLES:
        source,runs = read_groups(role)
        old = pd.read_csv(original.DEST/f'{role}_predictions.csv',dtype=str).set_index('image_id')
        old.index = old.index.astype(int)
        before = source.before
        pred = {method:before.copy() for method in [*(str(s) for s in SEEDS),'four','five']}
        for name, members in eligible_groups(source,5,12):
            idx = rows.index.get_indexer(members)
            protected = (spots[np.ix_(idx,idx)]>=24) | together(source.loc[members,'all'])
            votes = np.zeros(protected.shape,int)
            a,b = np.triu_indices(len(members),1)
            for seed, subsets in runs.items():
                direct = protected.copy()
                for side in SIDES:
                    direct |= together(subsets.loc[members,side])
                parts = components(direct)
                separated = ~together(parts)
                votes += separated
                if seed==105:
                    assert np.array_equal(~separated,together(old.loc[members,'expanded_medium']))
                    initial = separated
                assign(pred[str(seed)],members,name,parts,'reference107')
            for k, method in [(4,'four'),(5,'five')]:
                keep = ~(initial & (votes>=k))
                parts = components(keep)
                assign(pred[method],members,name,parts,'reference107')
            for i,j in zip(a,b,strict=True):
                if votes[i,j]:
                    x,y = members[i],members[j]
                    trace.append(dict(role=role,group=name,size=len(members),a=x,b=y,old_cut=initial[i,j],
                                      repeat_votes=votes[i,j],four=pred['four'].at[x]!=pred['four'].at[y],
                                      five=pred['five'].at[x]!=pred['five'].at[y],
                                      wrong_before=None if role=='test' else rows.at[x,'identity']!=rows.at[y,'identity']))
        assert np.array_equal(together(pred['105']),together(old.expanded_medium))
        for method in pred:
            reports.extend(dict(method=method,**stats) for stats in measure(role,before,pred[method]))
            removed.append(original.removed_pairs(role,before,pred[method],rows).assign(method=method))
        pd.DataFrame({'before':before,**pred}).to_csv(DEST/f'{role}_predictions.csv')
    scores = pd.DataFrame(reports)
    scores.to_csv(DEST/'evaluation.csv', index=False)
    pd.DataFrame(trace).to_csv(DEST/'votes.csv',index=False)
    pd.concat(removed,ignore_index=True).to_csv(DEST/'removed_pairs.csv',index=False)
    return scores


def select(scores):
    index = scores.set_index(['method','role','domain'])
    key = [('panel0','all'),('panel1','all'),('holdout','unseen')]
    for method in ('five','four'):
        rows = [index.loc[(method,role,domain)] for role,domain in key]
        enough = all(r.delta>0 and r.wrong_removed>=.9*r.removed for r in rows)
        if enough and 2*index.loc[(method,'test','all'),'removed']>=index.loc[('105','test','all'),'removed']:
            return method
    return None


def export_selected(scores):
    method = select(scores)
    if method is None:
        return
    base = OUT/'63_salamander_pattern/autonomous.csv'
    assert hashlib.sha256(base.read_bytes()).hexdigest()=='b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
    target = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
    assert pd.read_csv(base).set_index('image_id').loc[target.index,'cluster'].equals(target.before)
    if not np.array_equal(together(target[method]),together(target['105'])):
        export(base,{SALAMANDER:target[method]},DEST,filename='mloci_deleni_potvrzene_opakovanym_shlukovanim.csv')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assess-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4,user_api='blas'):
        if not args.assess_only:
            create()
        export_selected(assess())
