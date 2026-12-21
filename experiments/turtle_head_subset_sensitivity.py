"""Measure observability of the same-day turtle merges under fixed subset sampling."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.species_mean_ari import measured

ROOT = Path(__file__).resolve().parent
DEST = ROOT / '172_turtle_stable_head_merges'
PANELS = ('test', 'animals_a', 'animals_b')
STAGES = ('before_season', 'after_season')
TOLERANCE = 1e-12


def samples(panel_index, dates):
    for mode_index, mode in enumerate(('photos', 'days')):
        codes = np.arange(len(dates)) if mode == 'photos' else pd.factorize(dates, sort=True)[0]
        n = len(np.unique(codes))
        rng = np.random.default_rng(np.random.SeedSequence([172, panel_index, mode_index]))
        cuts = {25: n // 4, 50: n // 2, 75: n - n // 4}
        for replicate in range(256):
            order = rng.permutation(n)
            rank = np.argsort(order)[codes]
            for fraction, cutoff in cuts.items():
                complementary_cutoff = cuts[100 - fraction]
                for side, keep in enumerate((rank < cutoff, rank >= complementary_cutoff)):
                    yield mode, fraction, replicate, side, keep


def observed_cases(panel, photo_rows, changes, metrics):
    if panel == 'test':
        rows = photo_rows.loc[photo_rows.split == 'test'].copy()
    else:
        rows = photo_rows.loc[photo_rows.panel == panel].copy()
    rows = rows.set_index('image_id').sort_index()
    assert len(rows) == 500 and rows.index.is_unique and rows.date.notna().all()
    result = {}
    ix, jx = np.triu_indices(len(rows), k=1)
    for stage in STAGES:
        file = DEST / f'{panel}_{stage}_predictions.csv'
        pred = pd.read_csv(file, dtype={'before':str, 'fixed_one_day':str}).set_index('image_id').loc[rows.index]
        base = pd.factorize(pred.before)[0]
        head = pd.factorize(pred.fixed_one_day)[0]
        old = base[ix] == base[jx]
        new = head[ix] == head[jx]
        assert not np.any(old & ~new)
        left, right = ix[new & ~old], jx[new & ~old]
        date = rows.date.to_numpy()
        assert (date[left] == date[right]).all()
        pair_ids = set(zip(rows.index[left], rows.index[right], strict=True))
        recorded = changes.loc[(changes.panel == panel) & (changes.stage == stage), ['a','b']]
        assert pair_ids == set(recorded.itertuples(index=False, name=None))
        data = None
        if panel == 'test':
            assert len(pair_ids) == {'before_season':23, 'after_season':22}[stage]
        else:
            assert rows.identity.notna().all()
            truth = pd.factorize(rows.identity)[0]
            joint = [np.unique(np.column_stack([truth, x]), axis=0, return_inverse=True)[1] for x in (base, head)]
            data = np.stack([truth, base, head, *joint])
            baseline = adjusted_rand_score(truth, base)
            candidate = adjusted_rand_score(truth, head)
            np.testing.assert_allclose(measured(data), [baseline, candidate], atol=TOLERANCE, rtol=0)
            full = metrics.loc[(panel, stage), 'macro_delta']
            np.testing.assert_allclose((candidate - baseline)/4, full, atol=TOLERANCE, rtol=0)
        result[stage] = left, right, data
    return rows.date, result


def main():
    photo_rows = pd.read_csv(ROOT/'169_turtle_cross_side_transfer/photos.csv')
    changes = pd.concat([pd.read_csv(DEST/f'{part}_pairs.csv.gz').query("method == 'fixed_one_day'")
                         for part in ('archive', 'extra')])
    metrics = pd.read_csv(DEST/'extra_evaluation.csv').query("method == 'fixed_one_day'").set_index(['panel','stage'])
    draws = []
    for panel_index, panel in enumerate(PANELS):
        dates, cases = observed_cases(panel, photo_rows, changes, metrics)
        for mode, fraction, replicate, side, keep in samples(panel_index, dates):
            n = int(keep.sum())
            for stage, (left, right, data) in cases.items():
                captured = int((keep[left] & keep[right]).sum())
                delta = np.nan
                if data is not None:
                    early, late = measured(data[:,keep])
                    delta = (late - early)/4
                    if captured == 0:
                        assert abs(delta) < TOLERANCE
                draws.append((panel, stage, mode, fraction, replicate, side, n, captured, delta))
    raw = pd.DataFrame(draws, columns=['panel','stage','mode','percent','replicate','side','photos','pairs','macro_delta'])
    assert len(raw) == len(PANELS)*len(STAGES)*2*3*256*2
    raw.to_csv(DEST/'subset_draws.csv.gz', index=False)
    summary = []
    for key, frame in raw.groupby(['panel','stage','mode','percent'], sort=False):
        delta = frame.macro_delta.dropna()
        row = dict(zip(['panel','stage','mode','percent'], key, strict=True))
        row.update(draws=len(frame), photos_p05=frame.photos.quantile(.05), photos_p95=frame.photos.quantile(.95),
                   pairs_mean=frame.pairs.mean(), pairs_p05=frame.pairs.quantile(.05),
                   pairs_median=frame.pairs.median(), pairs_p95=frame.pairs.quantile(.95),
                   zero_pairs=(frame.pairs == 0).mean())
        if len(delta):
            row.update(delta_p05=delta.quantile(.05), delta_median=delta.median(), delta_p95=delta.quantile(.95),
                       delta_mean=delta.mean(), positive=(delta > TOLERANCE).mean(), zero=(delta.abs() <= TOLERANCE).mean(),
                       negative=(delta < -TOLERANCE).mean())
        summary.append(row)
    result = pd.DataFrame(summary)
    assert (result.draws == 512).all()
    result.to_csv(DEST/'subset_sensitivity.csv', index=False)


if __name__ == '__main__':
    main()
