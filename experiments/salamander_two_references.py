"""Verify a gallery identity against two references and test splits on held-out groups."""
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from experiments import graphs
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_anchor_split import tests
from experiments.salamander_density_panels import DEST as DENSITY

DEST = graphs.OUT / '80_salamander_two_references'
FIXED = (80, 48, 16, False)
SINGLE = (80, 0, 16, False)


def votes(rows, raw, query, refs, *, hide_own=False):
    q, r = rows.index.get_indexer(query), rows.index.get_indexer(refs)
    assert min(q.min(), r.min()) >= 0
    score = raw[np.ix_(q, r)].astype(int)
    names = rows.loc[refs].identity.to_numpy(dtype=str)
    dates = rows.loc[refs].date.fillna('').to_numpy(dtype=str)
    assert rows.loc[refs].identity.notna().all()
    score[q[:, None] == r] = -1
    if hide_own:
        score[rows.loc[query].identity.to_numpy(dtype=str)[:, None] == names] = -1
    i = np.arange(len(query))
    best = score.argmax(axis=1)
    best_name = names[best]
    same = names == best_name[:, None]
    other = np.where(same, -1, score).max(axis=1)
    first = score[i, best].copy()
    score[i, best] = -1
    possible = np.where(same, score, -1)
    second = possible.max(axis=1)
    distinct_dates = (dates != '') & (dates[best, None] != '') & (dates != dates[best, None])
    dated = np.where(distinct_dates, possible, -1).max(axis=1)
    return pd.DataFrame(dict(anchor=best_name, first=first, second=second, dated=dated,
                             other=other, truth=rows.loc[query].identity), index=query)


def accepted(frame, rule):
    if rule is None:
        return np.zeros(len(frame), dtype=bool)
    first, second, margin, dated = rule
    support = frame['dated' if dated else 'second'] if second else frame['first']
    return (frame['first'].ge(first) & support.ge(second) & (support-frame.other).ge(margin)).to_numpy()


def leave_out(rows, raw, query, refs):
    return pd.concat([votes(rows, raw, query, refs, hide_own=hidden).assign(hidden=hidden)
                      for hidden in (False, True)])


def quality(frame, rule):
    keep = frame[accepted(frame, rule)]
    right = keep.anchor.eq(keep.truth)
    return dict(correct=int(right.sum()), errors=int((~right).sum()),
                unique_correct=keep[right].index.nunique(), identities=keep[right].truth.nunique(),
                false_hidden=int(keep.hidden.sum()) if 'hidden' in frame else None)


def calibrate(frame):
    result = []
    eligible = []
    for rule in product((48,64,80), (24,40,48,64), (8,16,24), (False,True)):
        if rule[1] > rule[0]:
            continue
        out = quality(frame, rule)
        result.append(dict(first=rule[0], second=rule[1], margin=rule[2], dated=rule[3], **out))
        if out['errors'] == 0 and out['unique_correct'] >= 8 and out['identities'] >= 4:
            eligible.append((out['unique_correct'], not rule[3], rule))
    return max(eligible)[-1] if eligible else None, result


def episode(rows, panel, seed):
    rng = np.random.default_rng(seed)
    refs = []
    for _, group in rows.loc[panel].groupby('identity'):
        if len(group) >= 2 and rng.random() < .65:
            refs.extend(rng.choice(group.index, min(2, len(group)-1), replace=False))
    return panel.difference(refs), pd.Index(refs)


def partition(keys, evidence, raw, rows):
    blank = np.zeros(len(keys), dtype=int)
    chosen = evidence.loc[keys]
    if chosen.anchor.nunique() < 2:
        return blank, blank
    positions = rows.index.get_indexer(keys)
    count, components = connected_components(raw[np.ix_(positions, positions)] >= 24, directed=False)
    assigned = np.full(len(keys), '', dtype=object)
    for c in range(count):
        here = components == c
        names = chosen.anchor.iloc[np.flatnonzero(here)].dropna().unique()
        if len(names) > 1:
            return blank, blank
        if len(names):
            assigned[here] = names[0]
    _, all_groups = np.unique(assigned, return_inverse=True)
    sizes = pd.Series(assigned[assigned != '']).value_counts()
    tied = sizes.index[sizes.eq(sizes.min())]
    margins = chosen.groupby('anchor').margin.max().loc[tied]
    isolated = margins.sort_index().idxmax()
    return all_groups, (assigned == isolated).astype(int)


def marks(frame, rule):
    result = frame[['anchor']].copy()
    result.loc[~accepted(frame, rule), 'anchor'] = pd.NA
    support = frame['dated' if rule and rule[3] else 'second']
    result['margin'] = support - frame.other
    return result


def natural(prior, dorsal):
    pure = dorsal.loc[prior.index].groupby(prior).all()
    mask = prior.isin(pure.index[pure])
    return prior.astype(str).where(mask, pd.Series([f'individual_{i}' for i in prior.index], index=prior.index))


def check_groups(rows, raw, data, frame, candidates, rule, mode, role, seed):
    marked = marks(frame, rule)
    for kind, group, keys in candidates:
        truth = rows.loc[keys].identity.to_numpy()
        known = role != 'test'
        all_groups, minimum = partition(keys, marked, raw, rows)
        for variant, prediction in [('all', all_groups), ('minimum', minimum)]:
            details = audit(np.zeros(len(keys), dtype=int), prediction, truth if known else None)
            data.append(dict(role=role, seed=seed, rule=mode, kind=kind, group=group, variant=variant,
                             images=len(keys), **details))


def main():
    rows, raw, banks = load()
    dorsal = rows.orientation.eq('top')
    panels, parents = {}, {}
    for role in ('panel0','panel1','holdout','test'):
        frame = pd.read_csv(DENSITY / f'{role}_groups.csv', dtype={'base':str}).set_index('image_id')
        parents[role] = natural(frame.base, dorsal)
        panels[role] = frame.index[dorsal.loc[frame.index]]
    gallery = panels['panel0'].union(panels['panel1'])
    held_truth = set(rows.loc[parents['holdout'].index].identity)
    assert rows.loc[gallery].split.eq('train').all()
    assert not set(rows.loc[panels['panel0']].identity).intersection(rows.loc[panels['panel1']].identity)
    calibration, choices, sweeps = {}, {}, []
    for role in ('panel0','panel1'):
        ids = panels[role]
        calibration[role] = leave_out(rows, raw, ids, ids)
    unexposed = gallery[~rows.loc[gallery].identity.isin(held_truth)]
    for role, selection in [('panel0',calibration['panel1']),('panel1',calibration['panel0']),
                            ('holdout',leave_out(rows,raw,unexposed,unexposed)),
                            ('test',pd.concat(list(calibration.values())))]:
        choices[role], grid = calibrate(selection)
        sweeps.extend(dict(transfer_to=role, **entry) for entry in grid)
    pd.DataFrame(sweeps).to_csv(DEST/'calibration.csv', index=False)
    (DEST/'rules.json').write_text(json.dumps(choices, indent=2)+'\n')
    report, vote_metrics, retrieval_frames = [], [], []
    combined = (banks[0]+banks[1])/2
    for role in panels:
        rules = {'fixed':FIXED, 'calibrated':choices[role]}
        if role.startswith('panel'):
            population = panels[role]
            retrieval = leave_out(rows, raw, population, gallery)
            retrieval_frames.append(retrieval.assign(role=role))
            for name, rule in {**rules,'single':SINGLE}.items():
                for hidden, block in retrieval.groupby('hidden'):
                    vote_metrics.append(dict(role=role, check='leave_out', seed=-1, hidden=hidden,
                                             rule=name, queries=len(block), **quality(block,rule)))
            other = panels['panel1' if role=='panel0' else 'panel0']
            episodes = []
            for seed in range(12):
                q, own = episode(rows, population, 80000+seed)
                episodes.append((seed, q, own.union(other)))
        else:
            episodes = [(-1,panels[role],gallery.difference(parents[role].index))]
        for seed, query, refs in episodes:
            assert query.intersection(refs).empty
            frame = votes(rows, raw, query, refs)
            if role in ('holdout','test'):
                frame.to_csv(DEST/f'{role}_votes.csv')
            if role == 'test':
                candidates = [('density', name, pd.Index(ids)) for name,ids in
                              parents[role].loc[query].groupby(parents[role].loc[query]).groups.items()
                              if len(ids) >= 5]
            else:
                candidates = tests(rows, combined, query, parents[role], 80100+seed)
            for mode, rule in rules.items():
                if role != 'test':
                    vote_metrics.append(dict(role=role, check='batch', seed=seed, hidden=None,
                                             rule=mode, queries=len(frame), **quality(frame,rule)))
                check_groups(rows, raw, report, frame, candidates, rule, mode, role, seed)
                if role in ('holdout','test'):
                    prior = pd.read_csv(DENSITY/f'{role}_groups.csv',dtype={'base':str}).set_index('image_id').base
                    out = pd.DataFrame({'base':prior})
                    for column in ('all','minimum'):
                        out[column] = prior.copy()
                    evidence = marks(frame,rule)
                    for kind, group, keys in candidates:
                        if kind != 'density':
                            continue
                        for column, labels in zip(('all','minimum'),partition(keys,evidence,raw,rows),strict=True):
                            if len(set(labels))>1:
                                largest=np.bincount(labels).argmax()
                                out.loc[keys,column]=[group if v==largest else f'{group}_galerie80_{v}' for v in labels]
                    out.to_csv(DEST/f'{role}_{mode}_groups.csv')
    pd.concat(retrieval_frames).to_csv(DEST/'retrieval.csv')
    pd.DataFrame(vote_metrics).to_csv(DEST/'gallery_metrics.csv',index=False)
    pd.DataFrame(report).to_csv(DEST/'group_metrics.csv',index=False)


if __name__ == '__main__':
    main()
