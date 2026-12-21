"""Reconcile intersecting lynx partitions using a probability estimate for each changed link."""
import json
import itertools

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import expit, logit
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lynx_masked_partition as masked
from experiments import lynx_two_backbones as both
from experiments import lynx_combined_ari as joint
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT / '155_lynx_local_consensus'
FEATURES = ['body_logit', 'both_logit', 'parent_link', 'proposal_link', 'same_flank', 'opposite']
PRIMARY = 'local_shift'


def safe_logit(p):
    return logit(np.clip(p, 1e-8, 1 - 1e-8))


def make_features():
    with np.load(masked.DEST / 'vectors.npz') as data:
        body = dict(data)
    ids = pd.Index(body.pop('ids'))
    with np.load(both.SPATIAL / 'spatial.npz') as data:
        second = dict(data)
    second['index'] = pd.Index(second.pop('ids'))
    original_models = joblib.load(masked.DEST / 'pair_models.joblib')
    spatial = joblib.load(both.DEST / 'pair_models.joblib')['spatial_regions']
    cases = both.paths()
    train_ids = set(META.identity.loc[cases['train'].index])
    cal_ids = set(META.identity.loc[cases['cal'].index])
    assert train_ids.isdisjoint(cal_ids)
    checks = []
    for role, base in cases.items():
        if role == 'train':
            continue
        if role not in ('cal', 'test'):
            assert (train_ids | cal_ids).isdisjoint(META.identity.loc[base.index])
        reference = pd.read_csv(both.DEST / f'{role}_predictions.csv').set_index('image_id').loc[base.index]
        prior, body_ok = masked.make_pairs(base, ids, body)
        scores = original_models['whole'].predict_proba(prior[masked.columns('whole')])[:, 1]
        scores[body_ok] = original_models['adapted'].predict_proba(prior.loc[body_ok, masked.columns('adapted')])[:, 1]
        features, mega_ok = both.mega(base, second)
        eligible = body_ok & mega_ok
        extended = scores.copy()
        inputs = pd.concat([prior[masked.columns('adapted')], features], axis=1)
        extended[eligible] = spatial.predict_proba(inputs.loc[eligible, spatial.feature_names_in_])[:, 1]
        inferred = fcluster(linkage(1 - scores, method='average'), .7, criterion='distance')
        raw = fcluster(linkage(1 - extended, method='average'), .62, criterion='distance')
        proposed = masked.partition(pd.factorize(base)[0], raw, 'merge')
        old = reference.parent135.to_numpy()
        new = reference.spatial_regions.to_numpy()
        err_old, err_new = disagreements(old, inferred), disagreements(new, proposed)
        checks.append(dict(panel=role, miew=err_old, spatial=err_new))
        assert err_old == err_new == 0, checks[-1]
        a, b = np.triu_indices(len(old), 1)
        data = np.column_stack([safe_logit(scores), safe_logit(extended), old[a] == old[b],
                                new[a] == new[b], prior.same_flank, prior.opposite])
        np.savez_compressed(DEST / f'{role}_pairs.npz', ids=base.index.to_numpy(), parent=old, proposal=new,
                            features=data.astype(np.float32))
        print(role, 'features', flush=True)
    pd.DataFrame(checks).to_csv(DEST / 'reproduction.csv', index=False)
    return list(cases.keys() - {'train'})


def matching(y):
    a, b = np.triu_indices(len(y), 1)
    return y[a] == y[b]


def estimate(features, target, keep, columns):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
    model.fit(features[keep][:, columns], target[keep])
    return model, target[keep].mean()


def adjust_prior(probability, prior):
    ratios = safe_logit(np.asarray(probability, dtype=np.float64)) - safe_logit(prior)
    prevalence = prior
    for _ in range(500):
        p = expit(ratios + safe_logit(prevalence))
        update = p.mean()
        if abs(update - prevalence) < 1e-8:
            break
        prevalence = update
    return expit(ratios + safe_logit(prevalence))


def expected_ari(links, correct, total, positive):
    chance = positive * links / total
    normalizer = (positive + links) / 2 - chance
    return (correct - chance) / normalizer if normalizer else 1.


def regroup(old, new, probability):
    probability = np.asarray(probability, dtype=np.float64)
    same = matching(old)
    positive = probability.sum()
    total = len(probability)
    best = expected_ari(same.sum(), probability[same].sum(), total, positive)
    answer = old.copy()
    atoms, part = np.unique(np.column_stack((old, new)), axis=0, return_inverse=True)
    sizes = np.bincount(part)
    matrix = squareform(probability)
    by_atom = np.zeros((len(atoms), len(matrix)))
    np.add.at(by_atom, part, matrix)
    sums = np.zeros((len(atoms), len(atoms)))
    np.add.at(sums, part, by_atom.T)
    links = (sizes * (sizes - 1) // 2).sum()
    correct = np.trace(sums) / 2
    alive = np.ones(len(atoms), dtype=bool)
    # A mixed group loses eligibility to join another group on that partition.
    tags = atoms.astype(int).copy()
    while True:
        score = expected_ari(links, correct, total, positive)
        if score > best + 1e-12:
            best, answer = score, part.copy()
        eligible = ((tags[:, None] == tags[None, :]) & (tags[:, None] >= 0)).any(axis=2)
        eligible &= alive[:, None] & alive[None, :]
        eligible = np.triu(eligible, 1)
        if not eligible.any():
            break
        means = np.where(eligible, sums / (sizes[:, None] * sizes[None, :]), -np.inf)
        left, right = np.unravel_index(means.argmax(), means.shape)
        links += sizes[left] * sizes[right]
        correct += sums[left, right]
        part[part == right] = left
        tags[left] = np.where(tags[left] == tags[right], tags[left], -1)
        sums[left, :] += sums[right, :]
        sums[:, left] = sums[left, :]
        sizes[left] += sizes[right]
        alive[right] = False
    actual = matching(answer)
    np.testing.assert_allclose(best, expected_ari(actual.sum(), probability[actual].sum(), total, positive), atol=1e-10)
    final = pd.DataFrame(dict(part=answer, old=old, new=new)).groupby('part').nunique()
    assert ((final.old == 1) | (final.new == 1)).all()
    assert not np.any((same == matching(new)) & (same != actual))
    return answer, best


def joint_panels():
    controls = joint.controls()
    rows = []
    for role in ('mixed', 'full_capped'):
        y, preds = joint.lookup(DEST / f'{role}_predictions.csv', ['parent135', PRIMARY], META.identity)
        parts = [joint.block(y, p) for p in preds]
        for salam, turtle, lizard in itertools.product(('new0', 'new1'), ('2019_20', '2021_22'), ('fresh130a', 'fresh130b')):
            others = [('salamander', salam), ('turtle', turtle), ('lizard', lizard)]
            for state in range(2):
                counts = sum(joint.block(controls[k][0], controls[k][1][state]) for k in others)
                assert counts[0] + len(y) == 2409
                before, after = [joint.ari(counts + block) for block in parts]
                rows.append(dict(panel=role, salamander=salam, turtle=turtle, lizard=lizard, state=state,
                                 before=before, after=after, delta=after-before,
                                 macro_delta=(joint.ari(parts[1])-joint.ari(parts[0]))/4))
    pd.DataFrame(rows).to_csv(DEST / 'joint_ari.csv', index=False)


def main():
    roles = make_features()
    with np.load(DEST / 'cal_pairs.npz') as archive:
        data = dict(archive)
    labels = META.identity.loc[data['ids']].to_numpy()
    a, b = np.triu_indices(len(labels), 1)
    target = matching(labels)
    diagnostics, results, sensitivity = [], [], []
    columns = {'local': np.arange(len(FEATURES)), 'miew': np.array([0, 2, 4, 5])}
    for fold, (train, test) in enumerate(GroupKFold(n_splits=3).split(labels, groups=labels)):
        fit = np.isin(a, train) & np.isin(b, train)
        check = np.isin(a, test) & np.isin(b, test)
        for name, cols in columns.items():
            reg, freq = estimate(data['features'], target, fit, cols)
            p = reg.predict_proba(data['features'][check][:, cols])[:, 1]
            for shifted in (False, True):
                v = adjust_prior(p, freq) if shifted else p
                pred, _ = regroup(data['parent'][test], data['proposal'][test], v)
                diagnostics.append(dict(fold=fold, method=name, shifted=shifted, animals=len(set(labels[test])),
                                        photos=len(test), predicted=v.mean(), observed=target[check].mean(),
                                        brier=brier_score_loss(target[check], v),
                                        delta=adjusted_rand_score(labels[test], pred) -
                                              adjusted_rand_score(labels[test], data['parent'][test])))
    pd.DataFrame(diagnostics).to_csv(DEST / 'calibration_folds.csv', index=False)
    models = {k: estimate(data['features'], target, np.ones_like(target), cols) for k, cols in columns.items()}
    joblib.dump(models, DEST / 'models.joblib')
    for role in sorted(roles):
        with np.load(DEST / f'{role}_pairs.npz') as archive:
            ids, old, new, x = [archive[k] for k in ('ids', 'parent', 'proposal', 'features')]
        y = META.identity.loc[ids].to_numpy() if role != 'test' else None
        estimates = {}
        for name, (reg, freq) in models.items():
            prob = reg.predict_proba(x[:, columns[name]])[:, 1]
            estimates[name + '_shift'] = adjust_prior(prob, freq)
            estimates[name + '_raw'] = prob
        if y is not None:
            estimates['known_labels'] = matching(y).astype(float)
        output = pd.DataFrame(dict(image_id=ids, parent135=old, spatial154=new)).set_index('image_id')
        for method, p in estimates.items():
            pred, expected = regroup(old, new, p)
            output[method] = pred
            metrics = audit(old, pred, y)
            if y is not None:
                metrics['delta'] = metrics['ari'] - adjusted_rand_score(y, old)
                metrics['observed_prevalence'] = matching(y).mean()
                if method == 'known_labels':
                    np.testing.assert_allclose(metrics['ari'], expected)
                if method == PRIMARY:
                    for omitted in np.unique(y):
                        keep = y != omitted
                        sensitivity.append(dict(panel=role, omitted=omitted,
                           delta=adjusted_rand_score(y[keep], pred[keep]) - adjusted_rand_score(y[keep], old[keep])))
            results.append(dict(panel=role, method=method, predicted_prevalence=p.mean(), expected_ari=expected, **metrics))
        output.to_csv(DEST / f'{role}_predictions.csv')
    df = pd.DataFrame(results)
    df.to_csv(DEST / 'evaluation.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(DEST / 'sensitivity.csv', index=False)
    joint_panels()
    primary = df[df.method == PRIMARY].set_index('panel')
    delta = primary.delta
    passes = delta.loc[['mixed', 'full_capped', 'unseen']].gt(0).all() and delta.loc[['panel_a', 'panel_b']].mean() > 0
    (DEST / 'decision.json').write_text(json.dumps(dict(transfer=bool(passes)), indent=2) + '\n')
    print(primary[['added', 'removed', 'delta']].to_string(), flush=True)


if __name__ == '__main__':
    main()
