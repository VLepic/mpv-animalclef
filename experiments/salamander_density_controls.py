"""Compare the fixed medium-group repair with spot-only and unanimous partitions."""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments import graphs
from experiments.pattern_clusters import audit
from experiments.salamander_density_panels import DEST as DENSITY

DEST = graphs.OUT / '79_salamander_density_controls'


def controls(groups, pairs):
    results = pd.DataFrame({'base': groups.base, 'combined': groups.combined_medium})
    for method in ('spot_components', 'unanimous'):
        results[method] = groups.base.copy()
    for _, block in pairs[pairs['size'].between(5, 12)].groupby('g'):
        keys = pd.Index(np.union1d(block.a, block.b))
        group = groups.loc[keys]
        assert group.base.nunique() == 1 and len(block) == len(keys) * (len(keys) - 1) // 2
        edge = np.eye(len(keys), dtype=bool)
        i = keys.get_indexer(block.a)
        j = keys.get_indexer(block.b)
        edge[i, j] = edge[j, i] = block.d.ge(24)
        agree = np.zeros_like(edge)
        for column in ('combined_medium', 'stability_medium', 'pigment_medium'):
            labels = group[column].to_numpy()
            agree |= labels[:, None] == labels
        for method, matrix in [('spot_components', edge), ('unanimous', agree)]:
            count, component = connected_components(matrix, directed=False)
            if count > 1:
                largest = np.bincount(component).argmax()
                base = group.base.iloc[0]
                results.loc[keys, method] = [
                    base if c == largest else f'{base}_{method}_{c}' for c in component
                ]
    return results


def summarize(role, selection, subset, truth):
    records, sensitivity = [], []
    base = subset.base
    before = adjusted_rand_score(truth, base) if truth is not None else None
    for method, pred in subset.drop(columns='base').items():
        counts = audit(base.to_numpy(), pred.to_numpy(), truth)
        assert counts['added'] == 0
        diff = audit(subset.combined.to_numpy(), pred.to_numpy(), None)
        counts['pair_disagreements_with_combined'] = diff['added'] + diff['removed']
        changed = pred.groupby(base).nunique().loc[lambda n: n > 1].index
        counts['changed_groups'] = len(changed)
        if truth is not None:
            counts.update(base_ari=before, delta=counts['ari'] - before)
            remaining_gains = []
            for name in changed:
                restored = pred.where(base.ne(name), base)
                gain = adjusted_rand_score(truth, restored) - before
                remaining_gains.append(gain)
                sensitivity.append(dict(role=role, selection=selection, method=method,
                                        restored_group=name, delta=gain))
            counts['minimum_gain_restoring_one'] = min(remaining_gains, default=0.)
        records.append(dict(role=role, selection=selection, images=len(subset), method=method, **counts))
    return records, sensitivity


def main():
    pairs = pd.read_csv(DENSITY / 'pair_evidence.csv')
    meta = graphs.META[graphs.META.dataset.eq(graphs.NAMES['salamander'])]
    known = meta[meta.role.eq('gallery')].identity
    report, leave_one = [], []
    for role, part in pairs.groupby('role'):
        path = DENSITY / f'{role}_groups.csv'
        groups = pd.read_csv(path, dtype=str).set_index('image_id')
        groups.index = groups.index.astype(int)
        results = controls(groups, part)
        results.to_csv(DEST / f'{role}_groups.csv')
        truth = meta.loc[groups.index].identity
        subsets = {'all': results}
        if role != 'test':
            subsets['outside_gallery'] = results[~truth.isin(known)]
        for selection, subset in subsets.items():
            y = truth.loc[subset.index].to_numpy() if role != 'test' else None
            records, sensitivity = summarize(role, selection, subset, y)
            report.extend(records)
            leave_one.extend(sensitivity)
    pd.DataFrame(report).to_csv(DEST / 'evaluation.csv', index=False)
    pd.DataFrame(leave_one).to_csv(DEST / 'leave_one_group.csv', index=False)


if __name__ == '__main__':
    main()
