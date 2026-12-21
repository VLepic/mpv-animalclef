"""Verify time-aware grouping against the archived turtle competition method."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import turtle_seasons as seasons
from experiments.pattern_clusters import audit

OUT = seasons.DEST.parent / '72_turtle_parent'


def corrections(base, image, calendar, dates):
    table = pd.DataFrame(dict(base=base, image=image, calendar=calendar, date=dates))
    merged = base.copy()
    split = base.copy()
    eligible = []
    for group, part in table.groupby('base', sort=True):
        size = len(part)
        if part[['image', 'calendar', 'date']].nunique().eq(1).all():
            first = part.iloc[0]
            eligible.append((first.image, first.calendar, first.date, group, size))
        if not 2 <= size <= 12 or part.image.nunique() == 1:
            continue
        image_classes = pd.factorize(part.image)[0]
        calendar_classes = pd.factorize(part.calendar)[0]
        if np.array_equal(image_classes, calendar_classes):
            removed = np.count_nonzero(np.triu(image_classes[:, None] != image_classes, 1))
            if removed <= 12:
                split.loc[part.index] = [f'{group}_sezona_{k}' for k in image_classes]

    buckets = pd.DataFrame(eligible, columns=['image', 'calendar', 'date', 'group', 'size'])
    for _, groups in buckets.groupby(['image', 'calendar', 'date']):
        # If three or more original groups agree, one pass only combines an
        # unambiguous pair. This avoids arbitrary ties between animals.
        if len(groups) != 2 or groups['size'].prod() > 12:
            continue
        first, second = groups.group.tolist()
        merged.loc[base.eq(second)] = first
    return {'split': split, 'merge': merged, 'full': calendar}


def evaluate(era, seed, base, pred, truth):
    stats = audit(base.to_numpy(), pred.to_numpy(), None if truth is None else truth.to_numpy())
    report = dict(era=era, seed=seed, images=len(pred), **stats)
    if truth is None:
        return report
    def gain(mask):
        return adjusted_rand_score(truth[mask], pred[mask]) - adjusted_rand_score(truth[mask], base[mask])
    report['base_ari'] = adjusted_rand_score(truth, base)
    report['delta'] = report['ari'] - report['base_ari']
    report['min_leave_one_id'] = min(gain(truth.ne(identity)) for identity in truth.unique())
    return report


def main():
    rows, vectors = seasons.load()
    test = rows.index[rows.split.eq('test')]
    profile = rows.loc[test].groupby('date').size().to_numpy()
    train = [seasons.sample(rows, 2010, 2016, profile, 71_000+s) for s in range(4)]
    models = seasons.fit_models(rows, vectors, train)
    rules = json.loads((seasons.DEST/'settings.json').read_text())['full']
    archive_path = seasons.DEST.parent/'60_species_lora/turtle/common_clusters.csv'
    anchor = pd.read_csv(archive_path).set_index('image_id').adapted_corrected.astype(str)
    parent = pd.read_csv(seasons.PARENT).set_index('image_id').cluster
    panels = []
    for era, lo, hi in [('2019_20', 2019, 2020), ('2021_22', 2021, 2022)]:
        pool = rows.index[rows.year.between(lo, hi)]
        scored = anchor.index[anchor.index.isin(pool)]
        other = pool.difference(scored)
        for seed in range(4):
            rng = np.random.default_rng(72_000+seed)
            fill = rng.choice(other, 500-len(scored), replace=False)
            panels.append((era, seed, pd.Index(np.r_[scored,fill]), scored, anchor.loc[scored]))
    panels.append(('test', 0, test, test, parent.loc[test]))
    reports = []
    for era, seed, ids, scored, base in panels:
        _, direct, timed = seasons.features(rows,vectors,ids)
        groups = {}
        for name, model, features in zip(('image','calendar'), models, (direct,timed), strict=True):
            prob = seasons.sim_matrix(model.predict_proba(features)[:,1], len(ids))
            group = seasons.labels(seasons.tree(prob), rules[name])
            groups[name] = pd.Series(group.astype(str), index=ids).loc[scored]
            if era == 'test':
                previous = pd.read_csv(seasons.DEST/f'test_{name}_full.csv').set_index('image_id')
                assert previous.after.astype(str).equals(groups[name].rename('after'))
        truth = None if era == 'test' else rows.loc[scored].identity
        preds = corrections(base, groups['image'], groups['calendar'], rows.loc[scored].date)
        output = pd.DataFrame(dict(base=base, **groups, **preds))
        output.to_csv(OUT/f'{era}_{seed}_groups.csv', index_label='image_id')
        for stage, pred in preds.items():
            reports.append(dict(stage=stage, **evaluate(era, seed, base, pred, truth)))
    result = pd.DataFrame(reports)
    result.to_csv(OUT/'evaluation.csv', index=False)
    print(result.groupby(['era','stage'])[['delta','added','removed','correct_added','wrong_removed','min_leave_one_id']].mean())


if __name__ == '__main__':
    main()
