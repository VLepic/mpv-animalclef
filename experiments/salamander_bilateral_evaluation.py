"""Measure bilateral gland evidence on identity-held rankings and complete dorsal clusters."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_connected_recaptures as connected
from experiments import salamander_dorsal_linkage as prior
from experiments.graphs import META
from experiments.local_reference import load
from experiments.salamander_bilateral_pores import DEST
from experiments.salamander_connected_training import designs
from experiments.salamander_mixed_vote import prepare

VARIANTS = ('body', 'right', 'bilateral', 'pores')
Q = (.02, .05, .10)


def inputs():
    rows, raw, _ = load()
    dorsal, patches = prior.pigments()
    ids, body = prepare()
    loc = ids.get_indexer(dorsal)
    assert rows.index.equals(ids) and loc.min() >= 0
    base = {k:v[np.ix_(loc, loc)] for k, v in body.items()} | patches
    raw = raw[np.ix_(loc, loc)]
    with np.load(DEST / 'similarities.npz') as data:
        pos = pd.Index(data['ids']).get_indexer(dorsal)
        assert pos.min() >= 0
        extra = {k:data[k][np.ix_(pos, pos)] for k in data.files if k != 'ids'}
    for metric in ('peak', 'texture', 'weaker'):
        extra['worse_' + metric] = np.minimum(extra['right_' + metric], extra['left_' + metric])
        extra['specific_' + metric] = (extra['right_' + metric] + extra['left_' + metric])/2 - extra['opposite_' + metric]
    with np.load(connected.DEST / 'adapted.npz') as archive:
        pos = pd.Index(archive['ids']).get_indexer(dorsal)
        assert pos.min() >= 0
        adapted = {fold:archive[fold][pos] @ archive[fold][pos].T for fold in designs()[0]}
    return dorsal, base, extra, adapted, raw


def fit_and_score(dorsal, base, extra, adapted, split):
    left, right = np.triu_indices(len(dorsal), 1)
    y = META.identity.loc[dorsal].to_numpy()
    truth = y[left] == y[right]
    allcols = {k:v[left, right] for k, v in (base | extra).items()}
    training = pd.DataFrame(allcols)
    rv = training.right_valid.ge(.999).to_numpy()
    lv = training.left_valid.ge(.999).to_numpy()
    scores, archive, calibration, thresholds = {}, {}, [], {}
    for fold, parts in split.items():
        training['adapted'] = adapted[fold][left, right]
        bcols = [*base, 'adapted']
        fit = dorsal.isin(parts['fit'])
        mask = fit[left] & fit[right]
        held = dorsal[dorsal.isin(parts['cal'])]
        specs = {'body': (bcols, np.ones_like(mask)), 'right': (bcols + [k for k in extra if k.startswith('right_')], rv),
                 'bilateral': (bcols + list(extra), rv & lv), 'pores': (list(extra), rv & lv)}
        for variant in VARIANTS:
            cols, valid = specs[variant]
            eligible = mask & valid
            reg = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500)).fit(training.loc[eligible, cols], truth[eligible])
            if variant in ('body', 'pores'):
                values = np.full((len(dorsal), len(dorsal)), -40.)
            else:
                values = scores[fold, 'body'].copy()
            output = np.clip(reg.decision_function(training.loc[valid, cols]), -40, 40)
            values[left[valid], right[valid]] = values[right[valid], left[valid]] = output
            archive[fold, variant] = reg
            scores[fold, variant] = values
            levels = []
            for name, group in META.loc[held].groupby('identity').groups.items():
                if len(group) < 2:
                    continue
                pos = dorsal.get_indexer(group)
                level = prior.last_merge(values[np.ix_(pos, pos)])
                levels.append(level)
                calibration.append(dict(fold=fold, variant=variant, identity=name, photos=len(group), level=level))
            for q in Q:
                thresholds[fold, variant, q] = np.quantile(levels, q, method='lower')
    joblib.dump(archive, DEST / 'models.joblib')
    pd.DataFrame(calibration).to_csv(DEST / 'calibration.csv', index=False)
    pd.DataFrame([dict(fold=f, variant=v, q=q, threshold=t) for (f,v,q),t in thresholds.items()]).to_csv(
        DEST / 'thresholds.csv', index=False)
    return scores, thresholds


def ranking(dorsal, scores, held):
    out = []
    pos = dorsal.get_indexer(held)
    assert pos.min() >= 0
    y = META.identity.loc[held].to_numpy()
    yy = pd.to_datetime(META.date.loc[held]).dt.year.to_numpy(dtype=float)
    a, b = np.triu_indices(len(held), 1)
    same = y[a] == y[b]
    between = np.isfinite(yy[a]) & np.isfinite(yy[b]) & (yy[a] != yy[b])
    for name in VARIANTS:
        values = np.median([v[np.ix_(pos, pos)] for (fold, variant), v in scores.items() if variant == name], axis=0)
        for setting, allowed in [('all', np.ones_like(same)), ('between_years', between)]:
            prob = values[a[allowed], b[allowed]]
            hits = same[allowed]
            mat = np.full(values.shape, -np.inf)
            mat[a[allowed], b[allowed]] = mat[b[allowed], a[allowed]] = prob
            query = np.unique(np.r_[a[allowed & same], b[allowed & same]])
            winner = mat.argmax(axis=1)
            out.append(dict(variant=name, scope=setting, pairs=len(prob), true_pairs=hits.sum(),
                            ap=average_precision_score(hits, prob), queries=len(query),
                            first=int((y[winner[query]] == y[query]).sum())))
    return pd.DataFrame(out)


def labels_for(views, raw, cut):
    a, b = np.triu_indices(len(raw), 1)
    tree = linkage(85-views[a, b], method='average')
    before = fcluster(tree, 85-cut, criterion='distance')
    return connected_components((before[:, None] == before) | (raw >= 24), directed=False)[1]


def main():
    design, chosen, ranks, groups, parents, giant = prior.evaluation_sets()
    dorsal, base, extra, adapted, raw = inputs()
    scores, thresholds = fit_and_score(dorsal, base, extra, adapted, design)
    _, control, target = designs()
    animals = set(META.identity.loc[np.r_[control, target]])
    held = dorsal[META.identity.loc[dorsal].isin(animals)]
    assert all(animals.isdisjoint(META.identity.loc[s['fit'].union(s['cal'])]) for s in design.values())
    ranking(dorsal, scores, held).to_csv(DEST / 'retrieval.csv', index=False)
    summaries, records, stability, all_edges, panel_scores = [], [], [], [], []
    for variant in VARIANTS:
        for q in Q:
            combined = np.median(np.stack([scores[f, variant]-thresholds[f, variant, q] for f in design]), axis=0)
            outputs, edges = {}, {}
            for name, panel_groups in groups.items():
                if name.endswith('_competition'):
                    continue  # Scores use only the two images; a second reference context is identical.
                prediction = parents[name].astype(str).copy() if name in parents else None
                removed_here = set()
                for tag, group in panel_groups.items():
                    pos = dorsal.get_indexer(group)
                    assert pos.min() >= 0
                    pred = labels_for(combined[np.ix_(pos, pos)], raw[np.ix_(pos, pos)], 0.)
                    known = META.identity.loc[group].notna().all()
                    row, pairs = connected.measure(group, pred, known, name, tag, q)
                    records.append(dict(variant=variant, **row))
                    pairs['a'], pairs['b'] = np.minimum(pairs.a, pairs.b), np.maximum(pairs.a, pairs.b)
                    all_edges.append(pairs.assign(variant=variant))
                    removed_here.update(map(tuple, pairs.loc[pairs.removed, ['a', 'b']].to_numpy()))
                    if prediction is not None and row['removed']:
                        prediction.loc[group] = [f'{tag}_pores158_{c}' for c in pred]
                edges[name] = removed_here
                if prediction is not None:
                    outputs[name] = prediction
                    if name in chosen.panel.to_list():
                        y = META.identity.loc[prediction.index]
                        original = adjusted_rand_score(y, parents[name])
                        delta = adjusted_rand_score(y, prediction) - original
                        panel_scores.append(dict(panel=name, variant=variant, q=q, before=original, delta=delta, macro_delta=delta/4))
            sims = []
            for name in ('new0_neighbours', 'new1_neighbours', 'holdout_neighbours'):
                overlap = set(giant.intersection(groups[name]['giant']))
                ref, updated = [{p for p in edges[k] if set(p) <= overlap} for k in ('test', name)]
                j = len(ref & updated)/len(ref | updated) if ref | updated else 1.
                sims.append(j)
                stability.append(dict(panel=name, variant=variant, q=q, shared=len(overlap),
                                      source=len(ref), other=len(updated), jaccard=j))
            relevant = pd.DataFrame([x for x in records if x['variant'] == variant and x['q'] == q])
            union = set().union(*(edges[name] for name in chosen.panel))
            correct = sum(META.identity.at[a] != META.identity.at[b] for a, b in union)
            stats = dict(variant=variant, q=q, removed=len(union), correct=correct, jaccard=min(sims),
                         test_removed=len(edges['test']))
            ok = bool(union) and correct/len(union) >= .95 and min(sims) >= .9 and bool(edges['test'])
            for pop in ('control_development', 'family_development'):
                field = relevant[relevant.panel == pop]
                retention = 1 - field.lost.sum()/field.true_pairs.sum()
                stats[pop.split('_')[0] + '_retention'] = retention
                ok &= retention >= .95
            ok &= all(edges[k] for k in chosen.loc[chosen['mode']!='uniform','panel'])
            stats['passes'] = bool(ok)
            summaries.append(stats)
            if variant == 'bilateral' and q == .05:
                for name, prediction in outputs.items():
                    pd.DataFrame(dict(before=parents[name], after=prediction)).to_csv(DEST / f'{name}_predictions.csv')
    summary = pd.DataFrame(summaries)
    summary.to_csv(DEST / 'summary.csv', index=False)
    pd.DataFrame(records).to_csv(DEST / 'groups.csv', index=False)
    pd.concat(all_edges, ignore_index=True).to_csv(DEST / 'pairs.csv.gz', index=False)
    pd.DataFrame(stability).to_csv(DEST / 'stability.csv', index=False)
    pd.DataFrame(panel_scores).to_csv(DEST / 'panel_ari.csv', index=False)
    main_row = summary.query("variant == 'bilateral' and q == .05").iloc[0]
    (DEST / 'decision.json').write_text(json.dumps(dict(transfer=bool(main_row.passes), test_removed=int(main_row.test_removed)), indent=2)+'\n')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
