"""Evaluate original and supervised lizard adapters on repeated captures and the HSU graph."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

from experiments.lizard_recapture_data import DEST as PANELS
from experiments.lizard_recapture_evaluate import leave_one_out, measure
from experiments.lizard_recapture_train import DEST

GAPS = (0., .005, .01, .02, .04, .08, .12)
MIN_SUPPORT = (.1, 2, 4, 8, 16, 24)


def ranking(similarity, truth, pairs):
    a, b = pairs.T
    same = truth[a] == truth[b]
    neighbors = np.argsort(-similarity, axis=1, kind='stable')[:, :-1]
    same_animal = truth[:, None] == truth[neighbors]
    eligible = same_animal.any(axis=1)
    ranks = same_animal[eligible].argmax(axis=1) + 1
    return dict(ap=average_precision_score(same, similarity[a, b]), queries=int(eligible.sum()),
                top1=int((ranks == 1).sum()), top5=int((ranks <= 5).sum()),
                mrr=float(np.mean(1. / ranks)))


def mutual_options(similarity, base, pairs, geometry):
    groups, labels = np.unique(base, return_inverse=True)
    n = len(groups)
    photo_to_group = np.column_stack([similarity[:, labels == group].max(axis=1) for group in range(n)])
    group_sim = np.stack([photo_to_group[labels == group].max(axis=0) for group in range(n)])
    np.fill_diagonal(group_sim, -np.inf)
    ordered = np.argsort(-group_sim, axis=1, kind='stable')[:, :2]
    best = ordered[:, 0]
    strict = group_sim[np.arange(n), best] > group_sim[np.arange(n), ordered[:, 1]]
    a, b = pairs.T
    left, right = labels[a], labels[b]
    possible = (left != right) & (best[left] == right) & (best[right] == left)
    possible &= strict[left] & strict[right] & (geometry > 0)
    rows = []
    for pos in np.flatnonzero(possible):
        i, j = a[pos], b[pos]
        others = (np.arange(n) != left[pos]) & (np.arange(n) != right[pos])
        limit = max(photo_to_group[i, others].max(), photo_to_group[j, others].max())
        gap = similarity[i, j] - limit
        if gap > 0:
            rows.append((groups[left[pos]], groups[right[pos]], i, j, gap, geometry[pos]))
    return pd.DataFrame(rows, columns=['left_group','right_group','i','j','gap','geometry'])


def merge(base, options, gap, support):
    pred = base.copy()
    if gap is None:
        return pred
    valid = options[(options.gap > gap) & (options.geometry >= support)]
    for left, right in valid[['left_group','right_group']].itertuples(index=False, name=None):
        kept, absorbed = min(left, right), max(left, right)
        pred[base == absorbed] = kept
    return pred


def main():
    keys = pd.read_csv(DEST/'keys.csv', dtype={'key':str}).set_index('image_id')
    with np.load(DEST/'vectors.npz') as data:
        assert np.array_equal(data['image_id'], keys.index)
        vectors = {'frozen':data['frozen'], 'texas_lora':np.load(DEST/'texas_adapter_vectors.npy'),
                   'balearic_lora':data['adapted']}
    known = pd.read_csv(PANELS/'photos.csv').set_index('image_id')
    pos = pd.Index(keys.key)
    rankings, evaluations, calibration, options_all, sensitivity = [], [], [], [], []
    training = pd.read_csv(DEST/'training_photos.csv')
    train_positions = pos.get_indexer(training.image_id)
    assert (train_positions >= 0).all()
    train_pairs = np.column_stack(np.triu_indices(len(training), 1))
    for label, bank in vectors.items():
        features = normalize(bank[train_positions])
        sim = features @ features.T
        np.fill_diagonal(sim, -np.inf)
        rankings.append(dict(role='train', model=label, **ranking(sim, training.identity.to_numpy(), train_pairs)))
    for role in ('cal', 'holdout', 'test'):
        evidence = pd.read_csv(PANELS/(role+'_evidence.csv.gz'), dtype={'left':str,'right':str})
        original = pd.read_csv(PANELS/(role+'_predictions.csv'), dtype={'image_id':str})
        ids = pd.Index(original.image_id)
        base = original.hsu.to_numpy()
        pairs = np.column_stack(np.triu_indices(len(ids), 1))
        assert np.array_equal(evidence[['left','right']].to_numpy(), ids.to_numpy()[pairs])
        truth = None if role == 'test' else known.loc[ids, 'identity'].to_numpy()
        if truth is not None:
            aliked = evidence.aliked.to_numpy()
            sift = evidence.sift.to_numpy()
            strength = np.maximum.reduce([np.minimum(aliked / 50, sift / 20),
                                          np.minimum(aliked / 45, sift / 35), sift / 85])
            local = np.full((len(ids), len(ids)), -np.inf)
            a, b = pairs.T
            local[a, b] = local[b, a] = strength
            rankings.append(dict(role=role, model='hsu_local', **ranking(local, truth, pairs)))
        outcome = original[['image_id', 'hsu']].copy()
        subset = pos.get_indexer(ids)
        assert (subset >= 0).all()
        rules = {} if role == 'cal' else json.loads((DEST/'rules.json').read_text())
        evaluations.append(dict(role=role, model='hsu', **measure(base, base, pairs, truth)))
        for label, vectors_all in vectors.items():
            emb = normalize(vectors_all[subset])
            sim = emb @ emb.T
            np.fill_diagonal(sim, -np.inf)
            if truth is not None:
                rankings.append(dict(role=role, model=label, **ranking(sim, truth, pairs)))
            options = mutual_options(sim, base, pairs, evidence.geometry_add.to_numpy())
            options_all.append(options.assign(role=role, model=label,
                                              image_a=ids.to_numpy()[options.i.to_numpy(dtype=int)],
                                              image_b=ids.to_numpy()[options.j.to_numpy(dtype=int)]))
            if role == 'cal':
                valid = []
                for gap in GAPS:
                    for support in MIN_SUPPORT:
                        pred = merge(base, options, gap, support)
                        result = measure(base, pred, pairs, truth)
                        calibration.append(dict(model=label, gap=gap, support=support, **result))
                        if result['added'] and result['good'] >= .95*result['added'] and result['helped'] >= 3 and result['delta'] > 0:
                            valid.append((result['delta'], -result['added'], support, gap))
                rules[label] = None
                if valid:
                    _, _, support, gap = max(valid)
                    rules[label] = dict(gap=gap, support=support)
            rule = rules[label] or dict(gap=None, support=None)
            pred = merge(base, options, **rule)
            report = measure(base, pred, pairs, truth)
            assert report['removed'] == 0
            if truth is not None:
                sensitivity.append(dict(role=role, model=label, **leave_one_out(base, pred, truth)))
                _, inv, counts = np.unique(truth, return_inverse=True, return_counts=True)
                _, pred_inv, sizes = np.unique(pred, return_inverse=True, return_counts=True)
                singleton = counts[inv] == 1
                _, old_inv, old_sizes = np.unique(base, return_inverse=True, return_counts=True)
                report['singletons_linked'] = int((singleton & (sizes[pred_inv] > 1)).sum())
                report['singletons_newly_linked'] = int((singleton & (sizes[pred_inv] > 1) & (old_sizes[old_inv] == 1)).sum())
            evaluations.append(dict(role=role, model=label, **report))
            outcome[label] = pred
        if role == 'cal':
            (DEST/'rules.json').write_text(json.dumps(rules, indent=2)+'\n')
            pd.DataFrame(calibration).to_csv(DEST/'calibration.csv', index=False)
        outcome.to_csv(DEST/(role+'_predictions.csv'), index=False)
    pd.concat(options_all, ignore_index=True).to_csv(DEST/'options.csv', index=False)
    pd.DataFrame(rankings).to_csv(DEST/'ranking.csv', index=False)
    pd.DataFrame(evaluations).to_csv(DEST/'evaluation.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/'sensitivity.csv', index=False)
    print(pd.DataFrame(rankings).to_string(index=False), flush=True)
    print(pd.DataFrame(evaluations).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
