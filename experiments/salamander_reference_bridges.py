"""Protect likely same-animal pairs through independent named reference images."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments import salamander_connected_recaptures as connected
from experiments import salamander_dorsal_linkage as linked
from experiments.graphs import META, OUT
from experiments.salamander_pore_gallery import scores

DEST = OUT / '160_salamander_reference_bridges'
MODES = ('direct', 'relative', 'witness')
LEVELS = {'main': (.95, .90, .95), 'guarded': (.98, .95, .98)}


def witnesses(matrix, keys, refs, ids):
    q = ids.get_indexer(keys)
    r = ids.get_indexer(refs)
    assert q.min() >= 0 and r.min() >= 0 and keys.intersection(refs).empty
    names = META.identity.loc[refs].to_numpy(dtype=str)
    clusters = [np.flatnonzero(names == n) for n in np.unique(names)]
    assert len(clusters) >= 6
    probe = matrix[np.ix_(q, r)]
    bank = matrix[np.ix_(r, r)]
    per_query = np.column_stack([probe[:, positions].max(axis=1) for positions in clusters])
    per_ref = np.column_stack([bank[:, positions].max(axis=1) for positions in clusters])
    for i, members in enumerate(clusters):
        per_ref[members, i] = -np.inf
    q5 = np.partition(per_query, -5, axis=1)[:, -5]
    r5 = np.partition(per_ref, -5, axis=1)[:, -5]
    raw = matrix[np.ix_(q, q)]
    relative = raw - np.maximum(q5[:, None], q5)
    normal = probe - np.maximum(q5[:, None], r5)
    pooled = relative.copy()
    for members in clusters:
        if len(members) < 2:
            continue
        data = normal[:, members]
        best_i = data.argmax(axis=1)
        last = np.partition(data, -2, axis=1)[:, -2:]
        second, first = last.T
        strength = np.minimum(first[:, None], first)
        other = np.maximum(np.minimum(first[:, None], second), np.minimum(second[:, None], first))
        bridge = np.where(best_i[:, None] == best_i, other, strength)
        pooled = np.maximum(pooled, bridge)
    return dict(direct=raw, relative=relative, witness=pooled)


def cal_threshold(keys, cal, values):
    scores_pair, all_years, all_animals = [], [], []
    for _, animals in META.loc[cal].groupby('identity').groups.items():
        if len(animals) < 2:
            continue
        pos = keys.get_indexer(animals)
        year = pd.to_datetime(META.date.loc[animals]).dt.year.to_numpy(dtype=float)
        a, b = np.triu_indices(len(pos), 1)
        vector = values[pos[a], pos[b]]
        levels = 100 - cophenet(linkage(100-vector, method='single'))
        scores_pair.extend(levels)
        all_animals.append(levels.min())
        all_years.extend(levels[(np.isfinite(year[a]) & np.isfinite(year[b])) & (year[a] != year[b])])
    groups = [np.sort(arr) for arr in (scores_pair, all_animals, all_years)]
    assert all(len(arr) for arr in groups)
    rules = {}
    for typ, needed in LEVELS.items():
        cap = min(arr[len(arr) - int(np.ceil(p * len(arr)))] for arr, p in zip(groups, needed, strict=True))
        assert all((arr >= cap).mean() + 1e-12 >= p for arr, p in zip(groups, needed, strict=True))
        rules[typ] = cap
    return rules, list(map(len, groups))


def main():
    ids, banks, raw = scores()
    design, chosen, ranks, groups, parents, giant = linked.evaluation_sets()
    records, edges_log, stable, panel_scores, limits = [], [], [], [], []
    results = {}
    for panel, parts in groups.items():
        if panel.endswith('_competition'):
            continue
        scope = pd.Index(sorted(set().union(*(set(g) for g in parts.values()))), name='image_id')
        full_panel = parents[panel].index if panel in parents else scope
        bank_votes = {(mode,level): np.zeros((len(scope),len(scope)), dtype='int8') for mode in MODES for level in LEVELS}
        for fold, split in design.items():
            cal = ids[ids.isin(split['cal'])]
            refs = ids[ids.isin(split['fit']) & ~ids.isin(full_panel)]
            # Calibration shares no identity with targets or references. Additional unknown-context
            # images from development panels can affect the stress group, but never serve as references.
            keys = scope.union(cal)
            assert META.identity.loc[cal].notna().all()
            assert set(META.identity.loc[refs]).isdisjoint(META.identity.loc[cal])
            matrices = witnesses(banks[fold,'bilateral'], keys, refs, ids)
            pos = keys.get_indexer(scope)
            for mode, matrix in matrices.items():
                thresholds, n = cal_threshold(keys, cal, matrix)
                for level, cut in thresholds.items():
                    limits.append(dict(panel=panel, fold=fold, mode=mode, level=level, cut=cut, references=len(refs),
                                       pairs=n[0], animals=n[1], different_year=n[2]))
                    bank_votes[mode,level] += (matrix[np.ix_(pos,pos)] >= cut-1e-10)
        raw_subset = raw[np.ix_(ids.get_indexer(scope), ids.get_indexer(scope))]
        for (mode, level), votes in bank_votes.items():
            graph = (votes >= 2) | (raw_subset >= 24) | np.eye(len(scope), dtype=bool)
            for policy in ('small', 'all'):
                removals = set()
                pred = parents[panel].astype(str).copy() if panel in parents else None
                for tag, group in parts.items():
                    pos = scope.get_indexer(group)
                    _, labels = connected_components(graph[np.ix_(pos, pos)], directed=False)
                    if policy == 'small':
                        labels[np.bincount(labels)[labels] > 2] = labels.max() + 1
                    known = META.identity.loc[group].notna().all()
                    r, pairs = connected.measure(group, labels, known, panel, tag, 0)
                    r.pop('q')
                    records.append(dict(mode=mode, level=level, policy=policy, **r))
                    changed = pairs[pairs.removed].copy()
                    changed['a'], changed['b'] = np.minimum(changed.a, changed.b), np.maximum(changed.a, changed.b)
                    removals.update(map(tuple, changed[['a','b']].to_numpy()))
                    edges_log.append(changed.drop(columns='q').assign(mode=mode,level=level,policy=policy))
                    if pred is not None and r['removed']:
                        pred.loc[group] = [f'{tag}_bridge160_{c}' for c in labels]
                results[panel,mode,level,policy] = removals
                if panel in chosen.panel.to_list():
                    y = META.identity.loc[pred.index]
                    delta = adjusted_rand_score(y,pred) - adjusted_rand_score(y,parents[panel])
                    panel_scores.append(dict(panel=panel,mode=mode,level=level,policy=policy,delta=delta,macro_delta=delta/4))
                if pred is not None and (mode,level,policy) == ('witness','main','small'):
                    pd.DataFrame(dict(before=parents[panel], after=pred)).to_csv(DEST / f'{panel}_predictions.csv')
        print(panel, flush=True)
    stats = pd.DataFrame(records)
    summaries = []
    for (mode, level, policy), field in stats.groupby(['mode','level','policy']):
        tag = mode,level,policy
        cut = set().union(*(results[(p,*tag)] for p in chosen.panel))
        correct = sum(META.identity.at[a] != META.identity.at[b] for a,b in cut)
        possible = {k: 1 - g.lost.sum()/g.true_pairs.sum() for k,g in
                    field[field.panel.isin(['control_development','family_development'])].groupby('panel')}
        js = []
        for name in ('new0_neighbours', 'new1_neighbours', 'holdout_neighbours'):
            overlap = set(giant.intersection(groups[name]['giant']))
            x, y = [{p for p in results[(k,*tag)] if set(p) <= overlap} for k in ('test', name)]
            j = len(x & y)/len(x | y) if x | y else 1.
            stable.append(dict(mode=mode,level=level,policy=policy,panel=name,source=len(x),other=len(y),jaccard=j))
            js.append(j)
        test_n = len(results[('test',*tag)])
        enough = all(results[(k,*tag)] for k in chosen.loc[chosen['mode']!='uniform','panel'])
        passes = bool(cut) and correct/len(cut)>=.95 and min(possible.values())>=.95 and min(js)>=.90 and test_n>0 and enough
        summaries.append(dict(mode=mode,level=level,policy=policy,removed=len(cut),correct=correct,
                              test_removed=test_n,min_jaccard=min(js),passes=bool(passes),**possible))
    summary = pd.DataFrame(summaries)
    summary.to_csv(DEST/'summary.csv',index=False)
    stats.to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(stable).to_csv(DEST/'stability.csv',index=False)
    pd.DataFrame(limits).to_csv(DEST/'thresholds.csv',index=False)
    pd.DataFrame(panel_scores).to_csv(DEST/'panel_ari.csv',index=False)
    pd.concat(edges_log,ignore_index=True).to_csv(DEST/'removed_pairs.csv.gz',index=False)
    main_row = summary.query("mode=='witness' and level=='main' and policy=='small'").iloc[0]
    (DEST/'decision.json').write_text(json.dumps(dict(transfer=bool(main_row.passes),test_removed=int(main_row.test_removed)),indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
