"""Cluster lynx by repeated Markov transitions between body-image matches."""
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_masked_partition as masked
from experiments.lynx_two_backbones import paths
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT / '162_lynx_markov_flow'
KS = (12, 32, 64)
POWERS = (1.25, 1.5, 1.8, 2.1)
METHODS = ('weighted', 'uniform')


def probability(base, ids, vectors, models):
    features, valid = masked.make_pairs(base, ids, vectors)
    p = models['whole'].predict_proba(features[masked.columns('whole')])[:, 1]
    p[valid] = models['adapted'].predict_proba(features.loc[valid, masked.columns('adapted')])[:, 1]
    return p


def attractors(flow):
    peak = np.flatnonzero(np.diag(flow) >= .001)
    assert len(peak)
    # Multiple equivalent attractors can share all stationary mass in a community.
    # Require mutual support before combining their labels.
    core = flow[np.ix_(peak, peak)] >= .001
    _, communities = connected_components(core & core.T, directed=False)
    support = flow[peak]
    labels = communities[np.argmax(support, axis=0)]
    missing = support.max(axis=0) <= 0
    if missing.any():
        immediate = flow[:, missing].argmax(axis=0)
        labels[missing] = labels[immediate]
    return labels


@torch.inference_mode()
def cluster(p, k, method, exponents, device):
    scores = squareform(p).astype(np.float32)
    assert len(scores) > k
    selected = np.argpartition(scores, -k, axis=1)[:, -k:]
    edges = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(edges, selected, True, axis=1)
    edges = (edges | edges.T) & (scores >= .03)
    affinity = edges.astype(np.float32)
    if method == 'weighted':
        affinity *= scores ** 2
    np.fill_diagonal(affinity, 1)
    matrix = torch.from_numpy(affinity).to(device)
    matrix /= matrix.sum(dim=0)
    batch = matrix.expand(len(exponents), -1, -1).contiguous()
    power = torch.tensor(exponents, device=device)[:, None, None]
    converged = torch.zeros(len(power), dtype=torch.bool, device=device)
    iterations = np.full(len(power), 80)
    for it in range(1, 81):
        step = torch.bmm(batch, batch).pow_(power)
        step /= step.sum(dim=1, keepdim=True)
        step.masked_fill_(step < .0001, 0)
        step /= step.sum(dim=1, keepdim=True)
        error = (step - batch).abs().amax(dim=(1, 2))
        done = error < .00001
        first = (done & ~converged).cpu().numpy()
        iterations[first] = it
        batch = torch.where(converged[:, None, None], batch, step)
        converged |= done
        if converged.all():
            break
    outcome = batch.cpu().numpy()
    assert np.isfinite(outcome).all() and np.allclose(outcome.sum(axis=1), 1, atol=1e-4)
    for exponent, mat, nsteps in zip(exponents, outcome, iterations, strict=True):
        yield exponent, attractors(mat), int(nsteps)


def panels():
    cases = paths()
    training = cases.pop('train')
    frames = {}
    for panel, base in cases.items():
        name = '136_lynx_population_transfer' if panel in ('balanced', 'full_capped') else '135_lynx_masked_miew'
        path = OUT / name / f'{panel}_predictions.csv'
        prior = pd.read_csv(path).set_index('image_id').loc[base.index]
        frames[panel] = (base, prior.adapted)
    for i in range(4):
        name = f'cal_{i}'
        data = pd.read_csv(OUT/'156_lynx_group_gallery'/f'{name}_parents.csv').set_index('image_id')
        frames[name] = (data.parent84, data.parent135)
    train_names = set(META.identity.loc[training.index])
    cal_names = set(META.identity.loc[cases['cal'].index])
    assert train_names.isdisjoint(cal_names)
    for panel, (base, _) in frames.items():
        names = set(META.identity.loc[base.index].dropna())
        if panel.startswith('cal'):
            assert names <= cal_names
        else:
            assert names.isdisjoint(train_names | cal_names)
    return frames


def capped_samples(labels):
    rng = np.random.default_rng(162)
    groups = [np.flatnonzero(labels == y) for y in np.unique(labels)]
    return [np.concatenate([rng.choice(g, min(20, len(g)), replace=False) for g in groups]) for _ in range(8)]


def self_test(device):
    g = np.zeros((12, 12))
    g[:6, :6] = .95
    g[6:, 6:] = .80
    np.fill_diagonal(g, 0)
    for method in METHODS:
        for _, labels, _ in cluster(squareform(g), 6, method, (1.5, 2.1), device):
            assert adjusted_rand_score(np.arange(12) // 6, labels) == 1


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('highest')
    self_test(device)
    with np.load(masked.DEST/'vectors.npz') as data:
        vectors = dict(data)
    ids = pd.Index(vectors.pop('ids'))
    models = joblib.load(masked.DEST/'pair_models.joblib')
    frames = panels()
    scores, checks = {}, []
    for panel, (base, old) in frames.items():
        p = probability(base, ids, vectors, models)
        inferred = fcluster(linkage(1-p, method='average'), .7, criterion='distance')
        err = disagreements(old.to_numpy(), inferred)
        checks.append(dict(panel=panel, differences=err))
        assert err == 0, checks[-1]
        scores[panel] = p
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv', index=False)
    grid = []
    for panel, (base, old) in frames.items():
        if not panel.startswith('cal'):
            continue
        print(panel, flush=True)
        truth = META.identity.loc[base.index].to_numpy()
        old = old.to_numpy()
        samples = capped_samples(truth)
        baseline = adjusted_rand_score(truth, old)
        capped_base = np.mean([adjusted_rand_score(truth[ix], old[ix]) for ix in samples])
        for method, k in product(METHODS, KS):
            for power, pred, it in cluster(scores[panel], k, method, POWERS, device):
                result = adjusted_rand_score(truth, pred)
                cap = np.mean([adjusted_rand_score(truth[ix], pred[ix]) for ix in samples])
                grid.append(dict(panel=panel, method=method, k=k, power=power, full=result-baseline,
                                 capped=cap-capped_base, groups=len(np.unique(pred)), iterations=it))
    grid = pd.DataFrame(grid)
    grid.to_csv(DEST/'calibration.csv', index=False)
    perf = grid.groupby(['method','k','power'], as_index=False)[['full','capped']].mean()
    perf['criterion'] = perf[['full','capped']].min(axis=1)
    ranked = perf.sort_values(['criterion','k','power'], ascending=[False,True,True])
    ranked.to_csv(DEST/'settings.csv', index=False)
    picks = ranked.drop_duplicates('method').set_index('method')
    records, sensitivity = [], []
    for panel, (base, prior) in frames.items():
        if panel.startswith('cal'):
            continue
        print(panel, flush=True)
        old = prior.to_numpy()
        truth = META.identity.loc[base.index].to_numpy() if panel != 'test' else None
        output = pd.DataFrame({'parent135': old}, index=base.index)
        for method, rule in picks.iterrows():
            _, pred, it = next(cluster(scores[panel], int(rule.k), method, (rule.power,), device))
            row = audit(old, pred, truth)
            row.update(panel=panel, method=method, k=int(rule.k), power=rule.power, iterations=it, largest=int(pd.Series(pred).value_counts().max()))
            if truth is not None:
                row['delta'] = row['ari'] - adjusted_rand_score(truth, old)
                row['macro_delta'] = row['delta']/4
                if method=='weighted':
                    a, b = np.triu_indices(len(old), 1)
                    changed = (pred[a] == pred[b]) != (old[a] == old[b])
                    for animal in np.unique(truth):
                        keep = truth != animal
                        sensitivity.append(dict(panel=panel, omitted=animal, incident=int((changed & ~(keep[a]&keep[b])).sum()),
                                                delta=adjusted_rand_score(truth[keep],pred[keep])-adjusted_rand_score(truth[keep],old[keep])))
            records.append(row)
            output[method] = pred
        output.to_csv(DEST/f'{panel}_predictions.csv')
    res = pd.DataFrame(records)
    res.to_csv(DEST/'evaluation.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/'leave_one_out.csv', index=False)
    main = res[res.method == 'weighted'].set_index('panel')
    main_pass = (picks.at['weighted','criterion'] > 0 and main.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all()
                 and main.loc[['panel_a','panel_b'],'delta'].mean() > 0 and main.at['test','added'] + main.at['test','removed'] > 0)
    (DEST/'decision.json').write_text(json.dumps({'qualified_for_transfer_check':bool(main_pass)}, indent=2)+'\n')
    print(picks.to_string(), main[['groups','added','removed','delta']].to_string(), sep='\n', flush=True)


if __name__ == '__main__':
    main()
