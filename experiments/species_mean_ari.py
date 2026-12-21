"""Audit the five queued species updates with species-wise ARI and complementary held subsets."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.graphs import META, OUT, ROOT
from experiments.lynx_combined_ari import ari
from experiments.turtle_same_day_body import panels as turtle_panels

DEST = OUT / '157_species_mean_ari'


def read(path):
    frame = pd.read_csv(path, dtype=str).set_index('image_id')
    frame.index = frame.index.astype(int)
    assert frame.index.is_unique
    return frame


def cases():
    data = {}
    turtles = turtle_panels()
    approved = pd.read_csv(OUT / '131_turtle_season_audit/evaluation.csv').query("role!='test'")
    for role in approved.role:
        df = turtles[role]
        data[75, 'before_season', role] = (df.before_season, df.after_season)
    for p in (OUT / '135_lynx_masked_miew').glob('*_predictions.csv'):
        role = p.stem.removesuffix('_predictions')
        if role in ('test', 'cal'):
            continue
        df = read(p)
        if role in ('panel_a', 'panel_b'):
            prior = read(OUT / f'116_lynx_geometry_transfer/{role}_bases.csv')
            early, late = prior.parent, prior.planned
        else:
            prior = read(OUT / f'84_lynx_full_panel/{role}_predictions.csv')
            early, late = prior.base, prior.anonymous_agreement
        assert np.array_equal(pd.factorize(df.before)[0], pd.factorize(late.loc[df.index])[0])
        data[84, 'base', role] = (early, late)
        data[135, 'base', role] = (early, df.adapted)
        data[135, 'lynx84', role] = (df.before, df.adapted)
    for role in ('full_capped', 'balanced'):
        df = read(OUT / f'136_lynx_population_transfer/{role}_predictions.csv')
        early = read(OUT / f'136_lynx_population_transfer/{role}_parent.csv').final
        data[84, 'base', role] = (early, df.before)
        data[135, 'base', role] = (early, df.adapted)
        data[135, 'lynx84', role] = (df.before, df.adapted)
    for role in ('panel0', 'panel1', 'full', 'holdout', 'unseen'):
        df = read(OUT / f'107_salamander_density_repeats/{role}_predictions.csv')
        data[107, 'pattern63', role] = (df.before, df.five)
    for p in (OUT / '110_salamander_reference_overlap').glob('*_predictions.csv'):
        df = read(p)
        data[107, 'pattern63', p.stem.removesuffix('_predictions')] = (df.before, df.medium)
    for role in ('new0', 'new1'):
        df = read(OUT / f'109_salamander_density_transfer/{role}_predictions.csv')
        data[107, 'pattern63', role] = (df.pattern, df.pattern_medium)
    for role in ('new0', 'new1', 'holdout'):
        for parent in ('pattern63', 'density107'):
            df = read(OUT / f'148_salamander_joint_ari/{role}_{parent}.csv')
            data[146, parent, role] = (df.before, df.after)
    for p in (OUT / '147_salamander_mixed_panels').glob('*_predictions.csv'):
        role = p.stem.removesuffix('_predictions')
        new = read(p).majority
        old = read(p.with_name(role + '_stages.csv')).density107
        valid = META.identity.loc[old.index].dropna().index
        data[146, 'density107', role] = (old.loc[valid], new.loc[valid])
    return data


def pairs(codes):
    counts = np.bincount(codes)
    return int(counts @ (counts - 1) // 2)


def measured(x):
    y, old, new, first, second = x
    n, t = len(y), pairs(y)
    return np.array([ari(np.array([n, t, pairs(p), pairs(j)])) for p, j in ((old, first), (new, second))])


def evaluate():
    rows, draws = [], []
    for (number, parent, role), (old, new) in sorted(cases().items()):
        new = new.loc[old.index]
        y = META.identity.loc[old.index]
        assert old.notna().all() and new.notna().all() and y.notna().all()
        codes = [pd.factorize(s)[0] for s in (y, old, new)]
        for idx in (1, 2):
            codes.append(np.unique(np.column_stack((codes[0], codes[idx])), axis=0, return_inverse=True)[1])
        values = np.stack(codes)
        baseline, updated = measured(values)
        np.testing.assert_allclose([baseline, updated], [adjusted_rand_score(y, s) for s in (old, new)], atol=1e-12)
        full_delta = (updated - baseline) / 4
        # Both parents of a given method receive identical samples.
        seed = int.from_bytes(hashlib.sha256(f'157/{number}/{role}'.encode()).digest()[:4], 'big')
        rng = np.random.default_rng(seed)
        animals = np.unique(codes[0])
        rows.append(dict(experiment=number, parent=parent, panel=role, photos=len(y), animals=len(animals),
                         before=baseline, after=updated, species_delta=updated-baseline, macro_delta=full_delta))
        for mode, population in [('photos', np.arange(len(y))), ('animals', animals)]:
            if len(population) < 2:
                continue
            for replicate in range(256):
                chosen = rng.choice(population, len(population)//2, replace=False)
                mask = np.isin(codes[0] if mode == 'animals' else population, chosen)
                for side, keep in enumerate((mask, ~mask)):
                    if keep.sum() < 2:
                        continue
                    v = measured(values[:, keep])
                    draws.append(dict(experiment=number, parent=parent, panel=role, sampling=mode,
                                      replicate=replicate, half=side, photos=keep.sum(), macro_delta=(v[1]-v[0])/4))
    pd.DataFrame(rows).to_csv(DEST / 'panels.csv', index=False)
    stress = pd.DataFrame(draws)
    stress.to_csv(DEST / 'splits.csv.gz', index=False)
    stats = stress.groupby(['experiment', 'parent', 'panel', 'sampling']).macro_delta.agg(
        draws='size', median='median', q05=lambda x:x.quantile(.05), q95=lambda x:x.quantile(.95),
        positive=lambda x:(x > 1e-12).mean(), zero=lambda x:(x.abs() <= 1e-12).mean(), negative=lambda x:(x < -1e-12).mean())
    stats.to_csv(DEST / 'sensitivity.csv')


def historical_scale():
    folders = [ROOT / 'experiments/salamander_order', ROOT / 'experiments/lizard_gps']
    names = ('kaggle_result_v2.json', 'kaggle_result.json')
    receipts = [json.loads((p / name).read_text()) for p, name in zip(folders, names, strict=True)]
    assert [r['ref'] for r in receipts] == [58881112, 58882161]
    files = [p / r['fileName'] for p, r in zip(folders, receipts, strict=True)]
    for p, r in zip(files, receipts, strict=True):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r['downloaded_sha256']
    old, new = [read(p).cluster for p in files]
    assert old.index.equals(new.index) and len(old) == 2409
    a, b = np.triu_indices(len(old), 1)
    prior = old.to_numpy()[a] == old.to_numpy()[b]
    changed = new.to_numpy()[a] == new.to_numpy()[b]
    assert (changed & ~prior).sum() == 1 and not (prior & ~changed).any()
    bound_score = float(receipts[0]['publicScore']) - .000005
    codes = pd.factorize(old)[0]
    rng = np.random.default_rng(157)
    rows = []
    for frac in (.10, .25, .50, .75, 1.):
        for i in range(512 if frac < 1 else 1):
            idx = rng.choice(len(codes), round(frac * len(codes)), replace=False)
            p, total = pairs(codes[idx]), len(idx) * (len(idx)-1)//2
            assert p+1 < total/2
            limit = (2-bound_score)/(p+1)
            rows.append(dict(fraction=frac, sample=i, photos=len(idx), original_pairs=p, max_absolute_pooled_delta=limit))
    pd.DataFrame(rows).to_csv(DEST / 'historic_scale.csv', index=False)
    (DEST / 'history.json').write_text(json.dumps(dict(submissions=[r['ref'] for r in receipts],
         public_scores=[r['publicScore'] for r in receipts], changed_relations=int((prior != changed).sum()),
         changed_species=META.dataset.loc[old.index[a[prior != changed]]].item(), total_original_pairs=int(prior.sum())), indent=2)+'\n')


def lynx84_sizes(data):
    pairs_log = []
    selected = {role:(base, new) for (number, _, role),(base, new) in data.items() if number == 84}
    test = read(OUT / '84_lynx_full_panel/test_predictions.csv')
    selected['test'] = test.base, test.anonymous_agreement
    for role, (base, new) in selected.items():
        new = new.loc[base.index]
        old_sizes = base.map(base.value_counts()).to_numpy()
        a, b = np.triu_indices(len(base), 1)
        old_pair = base.to_numpy()[a] == base.to_numpy()[b]
        new_pair = new.to_numpy()[a] == new.to_numpy()[b]
        assert not np.any(old_pair & ~new_pair)
        a, b = a[new_pair & ~old_pair], b[new_pair & ~old_pair]
        y = META.identity.loc[base.index].to_numpy()
        ids = base.index.to_numpy()
        pairs_log.append(pd.DataFrame(dict(panel=role, left=np.minimum(ids[a], ids[b]), right=np.maximum(ids[a], ids[b]),
            smaller=np.minimum(old_sizes[a], old_sizes[b]), larger=np.maximum(old_sizes[a], old_sizes[b]),
            correct=y[a] == y[b] if role != 'test' else np.full(len(a), None))))
    pd.concat(pairs_log, ignore_index=True).to_csv(DEST / 'lynx84_pairs.csv', index=False)


if __name__ == '__main__':
    evaluate()
    historical_scale()
    lynx84_sizes(cases())
