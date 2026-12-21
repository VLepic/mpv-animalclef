"""Find previously separated dorsal recaptures by direct reciprocal group matching."""
import json
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META, OUT
from experiments.salamander_bilateral_evaluation import inputs
from experiments.salamander_large_dorsal import parents, profiles

DEST = OUT / '161_salamander_anonymous_glands'
BRANCHES = ('body', 'bilateral', 'pores')
METHODS = {'body': ('body',), 'bilateral': ('bilateral',), 'agree': BRANCHES}


def fit_matrices(ids, base, extra, adapted, fit):
    left, right = np.triu_indices(len(ids), 1)
    values = {k: v[left, right] for k, v in (base | extra).items()}
    values['adapted'] = adapted[left, right]
    both = (values['right_valid'] >= .999) & (values['left_valid'] >= .999)
    labels = META.identity.loc[ids].to_numpy()
    truth = labels[left] == labels[right]
    train = ids.isin(fit)
    train_pairs = train[left] & train[right]
    body_fields = [*base, 'adapted']
    result = {}
    for branch in BRANCHES:
        fields = {'body': body_fields, 'pores': list(extra), 'bilateral': body_fields + list(extra)}[branch]
        valid = np.ones_like(both) if branch == 'body' else both
        x = np.column_stack([values[k] for k in fields])
        eligible = train_pairs & valid
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
        model.fit(x[eligible], truth[eligible])
        if branch == 'bilateral':
            matrix = result['body'].copy()
        else:
            matrix = np.full((len(ids), len(ids)), -40, dtype=np.float32)
        logits = np.clip(model.decision_function(x[valid]), -40, 40)
        matrix[left[valid], right[valid]] = matrix[right[valid], left[valid]] = logits
        result[branch] = matrix
    return result


def partners(parent, ids, matrices):
    frame = parent[parent.index.isin(ids)].sort_values(kind='stable')
    codes, names = pd.factorize(frame)
    starts = np.flatnonzero(np.r_[True, np.diff(codes) != 0])
    sizes = np.diff(np.r_[starts, len(frame)])
    complete = parent.value_counts()[names].to_numpy() == sizes
    pos = ids.get_indexer(frame.index)
    neighbours, confidences = {}, {}
    rows = np.arange(len(names))
    for branch, mat in matrices.items():
        local = mat[np.ix_(pos, pos)]
        groups = np.minimum.reduceat(np.minimum.reduceat(local, starts), starts, axis=1)
        np.fill_diagonal(groups, -np.inf)
        best = groups.argmax(axis=1)
        best_score = groups[rows, best]
        runners = np.partition(groups, -2, axis=1)[:, -2]
        margin = best_score - runners
        neighbours[branch] = best
        confidences[branch] = np.minimum.reduce([best_score, margin, margin[best]])
    members = {name: tuple(map(int, parent.index[parent == name])) for name in names}
    result = {}
    for method, branches in METHODS.items():
        best = neighbours[branches[0]]
        ok = (rows < best) & complete & complete[best]
        for branch in branches:
            top = neighbours[branch]
            ok &= (top == best) & (top[best] == rows)
        confidence = np.minimum.reduce([confidences[b] for b in branches])
        ok &= confidence > 0
        result[method] = {(names[i], names[best[i]]): float(confidence[i]) for i in rows[ok]}
    return result, members


def calibrate(votes, members):
    trace = []
    for pair, score in votes.items():
        for left, right in product(members[pair[0]], members[pair[1]]):
            a, b = META.identity.at[left], META.identity.at[right]
            assert pd.notna(a) and pd.notna(b)
            trace.append(dict(score=score, correct=a == b, identity=a, left=left, right=right))
    frame = pd.DataFrame(trace, columns=['score','correct','identity','left','right'])
    for cut in np.sort(frame.score.unique()):
        retained = frame[frame.score >= cut]
        correct = retained[retained.correct.astype(bool)]
        if len(correct) >= 6 and len(correct) / len(retained) >= .95 and correct.identity.nunique() >= 3:
            return float(cut), frame
    return np.inf, frame


def evaluate(panel, method, rule, parent, votes, members):
    counts = Counter(pair for fold in votes for pair in fold[method, rule])
    selected = [pair for pair, n in counts.items() if n >= 2]
    flat = [name for pair in selected for name in pair]
    assert len(set(flat)) == len(flat)
    pred = parent.copy()
    changes = []
    for a, b in selected:
        pred.loc[list(members[b])] = a
        for left, right in product(members[a], members[b]):
            ta, tb = META.identity.loc[[left, right]]
            known = pd.notna(ta) and pd.notna(tb)
            i, j = sorted((left, right))
            changes.append(dict(panel=panel, method=method, rule=rule, left=i, right=j,
                                known=known, correct=(ta == tb) if known else None,
                                true_match=ta if known and ta == tb else None))
    truth = META.identity.loc[parent.index].dropna()
    delta = None
    if len(truth):
        delta = adjusted_rand_score(truth, pred.loc[truth.index]) - adjusted_rand_score(truth, parent.loc[truth.index])
    row = dict(panel=panel, method=method, rule=rule, merges=len(selected), added=len(changes),
               known=sum(c['known'] for c in changes), correct=sum(c['correct'] is True for c in changes),
               delta=delta, macro_delta=None if delta is None else delta / 4)
    return pred, changes, row


def main():
    ids, base, extra, _, _ = inputs()
    factors, routes = profiles()
    parent = {panel: parents(panel).astype(str) for panel in routes}
    actual = pd.read_csv(OUT/'148_salamander_joint_ari/test_density107.csv').set_index('image_id').after.astype(str)
    assert adjusted_rand_score(actual, parent['test'].loc[actual.index]) == 1
    parent['test'] = actual
    tables = {panel: [] for panel in routes}
    members, thresholds, trace = {}, [], []
    for fold, (folder, split, _) in factors.items():
        print(fold, flush=True)
        with np.load(folder/'adapted.npz') as data:
            pos = pd.Index(data['ids']).get_indexer(ids)
            assert pos.min() >= 0
            v = data[fold][pos].astype(np.float32)
        matrices = fit_matrices(ids, base, extra, v @ v.T, split['fit'])
        cal = pd.read_csv(folder/f'{fold}_cal_parent.csv').set_index('image_id').before.astype(str)
        assert set(cal.index) == set(split['cal'])
        proposed, groups = partners(cal, ids, matrices)
        cuts = {}
        for method, pairs in proposed.items():
            cut, detail = calibrate(pairs, groups)
            cuts[method] = cut
            thresholds.append(dict(fold=fold, method=method, cut=cut, candidate_pairs=len(detail),
                                   calibrated_pairs=int((detail.score >= cut).sum())))
            trace.append(detail.assign(fold=fold, method=method))
        used = set(META.identity.loc[split['fit'].union(split['cal'])])
        for panel, folds in routes.items():
            if fold not in folds:
                continue
            assert used.isdisjoint(META.identity.loc[parent[panel].index].dropna())
            scores, groups = partners(parent[panel], ids, matrices)
            members[panel] = groups
            votes = {}
            for method, pairs in scores.items():
                votes[method, 'calibrated'] = [p for p, score in pairs.items() if score >= cuts[method]]
                votes[method, 'fixed_zero'] = list(pairs)
            tables[panel].append(votes)
    pd.DataFrame(thresholds).to_csv(DEST/'thresholds.csv', index=False)
    pd.concat(trace).to_csv(DEST/'calibration.csv.gz', index=False)
    results, changes = [], []
    for panel in routes:
        assert len(tables[panel]) == 3
        frame = pd.DataFrame({'before': parent[panel]})
        for method, rule in product(METHODS, ('calibrated','fixed_zero')):
            pred, pairs, row = evaluate(panel, method, rule, parent[panel], tables[panel], members[panel])
            changes.extend(pairs)
            results.append(row)
            frame[f'{method}_{rule}'] = pred
        frame.to_csv(DEST/f'{panel}_predictions.csv')
    evaluation = pd.DataFrame(results)
    evaluation.to_csv(DEST/'evaluation.csv', index=False)
    pair_data = pd.DataFrame(changes, columns=['panel','method','rule','left','right','known','correct','true_match'])
    pair_data.to_csv(DEST/'changed_pairs.csv', index=False)
    summary = []
    for (method, rule), rows in evaluation.groupby(['method','rule']):
        d = pair_data.loc[(pair_data.method == method) & (pair_data.rule == rule) & pair_data.known.astype(bool)]
        unique = d.drop_duplicates(['left','right'])
        by = rows.set_index('panel')
        gains = by.loc[['new0','new1'],'delta']
        mixed = by.loc[by.index.str.contains('uniform|neighbours'),'delta']
        correct = int(unique.correct.sum())
        animals = unique.true_match.nunique()
        qualifies = (len(unique) > 0 and correct / len(unique) >= .95 and animals >= 4
                     and gains.gt(0).all() and by.at['holdout','delta'] >= 0
                     and mixed.ge(0).all() and mixed.gt(0).any() and by.at['test','added'] > 0)
        summary.append(dict(method=method, rule=rule, unique_known=len(unique), correct=correct, animals=animals,
                            test_added=int(by.at['test','added']), qualifies=bool(qualifies)))
    summary = pd.DataFrame(summary)
    summary.to_csv(DEST/'summary.csv', index=False)
    main = summary[(summary.method == 'agree') & (summary.rule == 'calibrated')].iloc[0]
    (DEST/'decision.json').write_text(json.dumps({'qualified_for_stability_test': bool(main.qualifies),
                                                'competition_pairs': int(main.test_added)}, indent=2)+'\n')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
