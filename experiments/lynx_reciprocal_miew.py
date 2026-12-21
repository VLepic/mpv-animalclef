"""Re-rank the frozen lynx verifier using weighted reciprocal neighborhoods."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT / '184_lynx_reciprocal_miew'
CUTS = (.18, .23, .30, .38, .45)
WEIGHTS = (.10, .25, .50)


def reciprocal(order, k):
    adjacency = np.zeros((len(order), len(order)), dtype=bool)
    np.put_along_axis(adjacency, order[:, :k+1], True, axis=1)
    return adjacency & adjacency.T


def neighborhood(scores, k=20):
    similarity = squareform(scores)
    np.fill_diagonal(similarity, 1)
    order = np.argsort(-similarity, axis=1, kind='stable')
    mutual = reciprocal(order, k)
    small = reciprocal(order, k//2)
    counts = small.sum(axis=1)
    encoded = np.zeros_like(similarity)
    for i, original in enumerate(mutual):
        neighbors = np.flatnonzero(original)
        coverage = small[neighbors][:, original].sum(axis=1)
        eligible = neighbors[3*coverage > 2*counts[neighbors]]
        expanded = original | small[eligible].any(axis=0)
        encoded[i, expanded] = np.exp(similarity[i, expanded]-1)
    encoded /= encoded.sum(axis=1, keepdims=True)
    expanded_queries = sum(encoded[order[:, j]] for j in range(6)) / 6
    return {'single': encoded, 'expanded': expanded_queries}


def weighted_jaccard(encoded):
    overlap = np.zeros_like(encoded)
    for column in encoded.T:
        rows = np.flatnonzero(column)
        values = column[rows]
        overlap[np.ix_(rows, rows)] += np.minimum.outer(values, values)
    assert np.allclose(np.diag(overlap), 1)
    overlap = squareform(overlap, checks=False).clip(0, 1)
    return overlap / (2-overlap)


def variants(prob):
    result = {'direct': prob}
    for name, encoded in neighborhood(prob).items():
        result[name] = weighted_jaccard(encoded)
    return result


def hierarchy(prob, correction, weight):
    return linkage(1 - ((1-weight)*prob + weight*correction), method='average')


def calibrate(panel, truth, old, similarities):
    limited = flow.capped_samples(truth)
    full_base = adjusted_rand_score(truth, old)
    cap_base = np.mean([adjusted_rand_score(truth[i], old[i]) for i in limited])
    records = []
    for method, corrected in similarities.items():
        for weight in ((0.,) if method == 'direct' else WEIGHTS):
            tree = hierarchy(similarities['direct'], corrected, weight)
            for cut in CUTS:
                pred = fcluster(tree, 1-cut, criterion='distance')
                full = adjusted_rand_score(truth, pred) - full_base
                cap = np.mean([adjusted_rand_score(truth[i], pred[i]) for i in limited]) - cap_base
                records.append(dict(panel=panel, method=method, weight=weight, cut=cut, full=full, capped=cap))
    return records


def frames():
    cases = flow.panels()
    mixed = OUT / '164_lynx_mixed_neighbours'
    for name in ('panel_a_mix0','panel_a_mix1','panel_b_mix0','panel_b_mix1'):
        data = pd.read_csv(mixed / f'{name}_predictions.csv').set_index('image_id')
        cases[name] = data.parent84, data.parent135
    return cases


def main():
    with np.load(masked.DEST / 'vectors.npz') as data:
        vectors = dict(data)
    image_ids = pd.Index(vectors.pop('ids'))
    models = joblib.load(masked.DEST / 'pair_models.joblib')
    cases = frames()
    checks = []

    def compute(name):
        base, prior = cases[name]
        prob = flow.probability(base, image_ids, vectors, models)
        rebuilt = fcluster(linkage(1-prob, method='average'), .7, criterion='distance')
        errors = disagreements(prior.to_numpy(), rebuilt)
        checks.append(dict(panel=name, rows=len(base), disagreements=errors))
        assert errors == 0, checks[-1]
        return variants(prob)

    grid = []
    for name, (base, prior) in cases.items():
        if name.startswith('cal'):
            grid.extend(calibrate(name, META.identity.loc[base.index].to_numpy(), prior.to_numpy(), compute(name)))
    grid = pd.DataFrame(grid)
    grid.to_csv(DEST / 'calibration.csv', index=False)
    ranking = grid.groupby(['method', 'weight', 'cut'], as_index=False)[['full','capped']].mean()
    ranking['criterion'] = ranking[['full', 'capped']].min(axis=1)
    ranking['cut_gap'] = abs(ranking.cut-.30)
    ranking = ranking.sort_values(['criterion','weight','cut_gap','cut'], ascending=[False,True,True,True])
    ranking.to_csv(DEST / 'settings.csv', index=False)
    picks = ranking.drop_duplicates('method').set_index('method')
    print(picks, flush=True)

    records = []
    for name, (base, prior) in cases.items():
        if name.startswith('cal'):
            continue
        scores = compute(name)
        truth = META.identity.loc[base.index]
        known = truth.notna().to_numpy()
        y = truth[known].to_numpy()
        old = prior.to_numpy()
        output = pd.DataFrame({'parent135': old}, index=base.index)
        for rule in picks.itertuples():
            tree = hierarchy(scores['direct'], scores[rule.Index], rule.weight)
            pred = fcluster(tree, 1-rule.cut, criterion='distance')
            full = audit(old, pred, None)
            row = dict(panel=name, method=rule.Index, known=len(y), groups=full['groups'],
                       full_added=full['added'], full_removed=full['removed'])
            if len(y):
                stats = audit(old[known], pred[known], y)
                row.update(known_added=stats['added'], known_removed=stats['removed'],
                           correct_added=stats['correct_added'], incorrect_removed=stats['wrong_removed'],
                           ari=stats['ari'], baseline=adjusted_rand_score(y, old[known]))
                row['delta'] = row['ari']-row['baseline']
            records.append(row)
            output[rule.Index] = pred
        output.to_csv(DEST / f'{name}_predictions.csv')
    stats = pd.DataFrame(records)
    stats.to_csv(DEST / 'evaluation.csv', index=False)
    pd.DataFrame(checks).to_csv(DEST / 'reproduction.csv', index=False)
    gains = stats.pivot(index='panel', columns='method', values='delta')
    required = ['mixed', 'full_capped']
    candidate = stats.query("method == 'expanded' and panel == 'test'").iloc[0]
    passed = ((gains.loc[required,'expanded'] > gains.loc[required,'direct']).all()
              and gains.loc[required+['unseen'],'expanded'].gt(0).all()
              and gains.loc[['panel_a','panel_b'],'expanded'].mean() > 0
              and gains.loc[gains.index.str.contains('_mix'),'expanded'].ge(0).all()
              and candidate.full_added + candidate.full_removed > 0)
    (DEST / 'decision.json').write_text(json.dumps({'qualified': bool(passed)}, indent=2)+'\n')
    print(gains, flush=True)


if __name__ == '__main__':
    main()
