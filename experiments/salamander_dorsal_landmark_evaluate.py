"""Evaluate calibrated dorsal-landmark disagreements inside real salamander clusters."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_dorsal_landmarks import DEST
from experiments.salamander_gland_texture import roles
from experiments.salamander_same_day_glands import panels


def sources():
    rows, spots, matrices = load()
    with np.load(DEST / 'similarities.npz') as data:
        ids = pd.Index(data['image_id'], name='image_id')
        loc = rows.index.get_indexer(ids)
        assert loc.min() >= 0 and ids.is_unique
        features = {name: m[np.ix_(loc, loc)] for name, m in
                    zip(['miew', 'lora', 'log_spots', 'relative_spots'], matrices, strict=True)}
        global_cols = list(features)
        for name in data.files:
            if name != 'image_id':
                features[name] = data[name]
    land_cols = [name for name in features if name not in global_cols]
    visible = np.stack([np.maximum(features[f'oriented{i}'], features[f'mirror{i}']) > -1.5
                        for i in range(4)]).sum(0)
    features['bands'] = visible
    land_cols.append('bands')
    for matrix in features.values():
        assert np.isfinite(matrix).all() and np.allclose(matrix, matrix.T, atol=1e-5)
    columns = dict(global_model=global_cols, landmarks=land_cols, combined=global_cols + land_cols)
    return ids, spots[np.ix_(loc, loc)], features, columns


def pairs(keys, ids, features):
    active = ids.intersection(keys)
    i, j = np.triu_indices(len(active), 1)
    loc = ids.get_indexer(active)
    a, b = loc[i], loc[j]
    frame = pd.DataFrame({name: values[a, b] for name, values in features.items()})
    frame['a'] = a
    frame['b'] = b
    truth = META.identity.loc[active]
    if truth.notna().all():
        y = truth.to_numpy(dtype=str)
        frame['same'] = y[i] == y[j]
    else:
        assert truth.isna().all()
    return frame


def learned(fit, calibration, columns):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
    model.fit(fit[columns], fit.same)
    usable = calibration[calibration.bands.ge(2)]
    scores = model.decision_function(usable[columns])
    positives = scores[usable.same]
    enough = len(positives) >= 20
    limits = np.quantile(positives, [.01, .05, .50]) if enough else [np.nan] * 3
    return model, dict(fit_pairs=len(fit), fit_positive=int(fit.same.sum()),
                       calibration_pairs=len(calibration), eligible=len(usable),
                       eligible_positive=len(positives), ap=average_precision_score(usable.same, scores),
                       q01=limits[0], q05=limits[1], median=limits[2])


def peel_group(protected, comparable, weak, above):
    count, membership = connected_components(protected, directed=False)
    options = {}
    ix = np.arange(len(membership))
    for k in range(count):
        take = membership == k
        if take.all():
            continue
        cross = take[:, None] & ~take[None, :]
        size = int(cross.sum())
        low = int(weak[cross].sum())
        if comparable[cross].sum() < .9 * size or low < .8 * size or above[cross].any():
            continue
        cut = tuple(ix[take] if take[0] else ix[~take])
        options[cut] = (low / size, -size)
    if options:
        top = max(options.values())
        winners = [cut for cut, rank in options.items() if rank == top]
        if len(winners) == 1:
            return np.isin(ix, winners[0]).astype(int)
    return np.zeros(len(ix), int)


def repair(base, ids, spots, comparable, score, threshold, median):
    predictions = {name: base.copy() for name in ('strict', 'peel')}
    records = []
    for group, members in base.groupby(base).groups.items():
        if len(members) < 5 or not META.orientation.loc[members].eq('top').all():
            continue
        pos = ids.get_indexer(members)
        assert pos.min() >= 0
        sub = np.ix_(pos, pos)
        available = comparable[sub]
        measured = score[sub]
        strong = spots[sub] >= 24
        weak = available & (measured < threshold)
        above = available & (measured >= median)
        _, strict = connected_components(~weak | strong, directed=False)
        peel = peel_group(strong, available, weak, above)
        a, b = np.triu_indices(len(members), 1)
        truth = META.identity.loc[members]
        for action, pieces in [('strict', strict), ('peel', peel)]:
            largest = np.bincount(pieces).argmax()
            cut = pieces[a] != pieces[b]
            wrong_removed = None
            if truth.notna().all():
                y = truth.to_numpy()
                wrong_removed = int((cut & (y[a] != y[b])).sum())
            if cut.any():
                predictions[action].loc[members] = [
                    group if piece == largest else f'{group}_dorsal106_{piece}' for piece in pieces]
            records.append(dict(group=group, size=len(members), action=action, pairs=len(a),
                                comparable=int(available[a,b].sum()), weak=int(weak[a,b].sum()),
                                protected=int(strong[a,b].sum()), removed=int(cut.sum()),
                                wrong_removed=wrong_removed))
    return predictions, records


def run():
    ids, spots, features, columns = sources()
    keys = roles()
    _, parents = panels()
    for role in ('panel0', 'panel1'):
        with np.load(OUT / '77_salamander_density' / f'{role}_density.npz') as data:
            parents[role] = {'density': pd.Series(data['base'].astype(str), index=data['image_id'])}
    frames = {role: pairs(k, ids, features) for role, k in keys.items()}
    protocols = {'original': ('fit', 'cal', ['common','extra','other','additional','full','test']),
                 'first': ('panel0_s0','panel0_s1',['panel1','test']),
                 'second': ('panel1_s0','panel1_s1',['panel0','test'])}
    calib, metrics, groups, pair_quality = [], [], [], []
    cached = {}
    stored = {}
    for pool, (fit_name, cal_name, targets) in protocols.items():
        fit, cal = frames[fit_name], frames[cal_name]
        fit_ids = set(META.identity.loc[keys[fit_name]])
        cal_ids = set(META.identity.loc[keys[cal_name]])
        assert fit_ids.isdisjoint(cal_ids)
        print(pool, 'fitting', len(fit), 'calibration', len(cal), flush=True)
        for name, fields in columns.items():
            model, parameters = learned(fit, cal, fields)
            positive = cal[cal.same & cal.bands.ge(2)]
            animals = META.identity.loc[ids[positive.a]].nunique()
            calib.append(dict(pool=pool, model=name, eligible_identities=animals, **parameters))
            for role in targets:
                assert (fit_ids | cal_ids).isdisjoint(META.identity.loc[keys[role]].dropna())
                observed = frames[role]
                a, b = observed.a.to_numpy(), observed.b.to_numpy()
                scores = model.decision_function(observed[fields])
                matrix = np.zeros(spots.shape, np.float32)
                matrix[a,b] = matrix[b,a] = scores
                usable = observed.bands.ge(2)
                quality = dict(pool=pool, model=name, role=role, pairs=len(observed), eligible=int(usable.sum()))
                if 'same' in observed:
                    quality.update(positives=int(observed.same[usable].sum()),
                                   ap=average_precision_score(observed.same[usable], scores[usable]))
                pair_quality.append(quality)
                for parent, base in parents[role].items():
                    assert set(base.index) == set(keys[role])
                    base = base.astype(str)
                    output = stored.setdefault((pool, role, parent), pd.DataFrame({'before':base}))
                    for q in ('q01', 'q05'):
                        preds, details = repair(base, ids, spots, features['bands'] >= 2, matrix,
                                                parameters[q], parameters['median'])
                        tag = dict(pool=pool, role=role, parent=parent, model=name, q=q)
                        groups.extend(dict(**tag, **detail) for detail in details)
                        for (action, guess), scale in product(preds.items(), ('medium', 'all')):
                            pred = guess if scale == 'all' else guess.where(base.map(base.value_counts()).le(12), base)
                            output['_'.join((name,q,action,scale))] = pred
                            domains = ['all'] if role == 'test' else ['all','unseen']
                            for domain in domains:
                                take = base.index if domain=='all' else base.index[~META.known_in_gallery.loc[base.index]]
                                if not len(take):
                                    continue
                                old = base.loc[take].to_numpy(dtype=str)
                                new = pred.loc[take].to_numpy(dtype=str)
                                cache_key = (role, parent, domain, tuple(new))
                                if cache_key not in cached:
                                    truth = None if role=='test' else META.identity.loc[take].to_numpy(dtype=str)
                                    stats = audit(old, new, truth)
                                    if truth is not None:
                                        stats['base_ari'] = adjusted_rand_score(truth, old)
                                        stats['delta'] = stats['ari'] - stats['base_ari']
                                    cached[cache_key] = stats
                                metrics.append(dict(**tag, action=action, scale=scale, domain=domain,
                                                    images=len(take), **cached[cache_key]))
    for (pool, role, parent), frame in stored.items():
        frame.index.name = 'image_id'
        frame.to_csv(DEST / f'{pool}_{role}_{parent}_predictions.csv.gz')
    for label, rows in [('calibration',calib), ('evaluation',metrics), ('groups',groups), ('pair_quality',pair_quality)]:
        pd.DataFrame(rows).to_csv(DEST / f'{label}.csv', index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=3, user_api='blas'):
        run()
