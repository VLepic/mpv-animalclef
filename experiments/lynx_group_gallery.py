"""Estimate the purity of a whole lynx group against each named reference identity."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments import lynx_two_backbones as both
from experiments.graphs import META
from experiments.lynx_flank_gallery import rivals
from experiments.lynx_group_gallery_panels import DEST
from experiments.pattern_clusters import audit

SCENARIOS = ('full', 'half_a', 'half_b')
CUTS = (.50, .60, .70, .75, .80, .85, .90, .925, .95, .975, .99, .995, .999)


class Gallery:
    def __init__(self):
        with np.load(both.original.DEST / 'vectors.npz') as data:
            self.ids = pd.Index(data['ids'])
            valid = data['valid'].astype(bool)
            whole = normalize(data['whole'])
            body = normalize(data['adapted'])
            self.sim = {'miew_whole': whole @ whole.T}
            self.sim['miew_body'] = np.where(valid[:, None] & valid, body @ body.T, self.sim['miew_whole'])
        with np.load(both.SPATIAL / 'spatial.npz') as data:
            pos = pd.Index(data['ids']).get_indexer(self.ids)
            assert pos.min() >= 0
            valid = data['mass'][pos].sum(axis=1) > 0
            whole = normalize(data['full'][pos].astype(np.float32))
            body = normalize(data['body'][pos].astype(np.float32))
            self.sim['mega_whole'] = whole @ whole.T
            self.sim['mega_body'] = np.where(valid[:, None] & valid, body @ body.T, self.sim['mega_whole'])
        self.names = META.identity.loc[self.ids]

    def features(self, base, refs, labelled):
        query = base.index
        assert query.intersection(refs).empty and self.names.loc[refs].notna().all()
        groupings = self.names.loc[refs].groupby(self.names.loc[refs], sort=True).groups
        names = np.array(list(groupings), dtype=str)
        counts = np.array([len(groupings[name]) for name in names])
        assert len(names) >= 2
        qpos = self.ids.get_indexer(query)
        assert qpos.min() >= 0
        features = {}
        for bank, matrix in self.sim.items():
            first = np.empty((len(query), len(names)), dtype=np.float32)
            second = np.empty_like(first)
            for i, name in enumerate(names):
                rpos = self.ids.get_indexer(groupings[name])
                assert rpos.min() >= 0
                scores = matrix[np.ix_(qpos, rpos)]
                if scores.shape[1] == 1:
                    first[:, i] = second[:, i] = scores[:, 0]
                else:
                    top = np.partition(scores, -2, axis=1)[:, -2:]
                    first[:, i], second[:, i] = top[:, 1], top[:, 0]
            other = rivals(first)
            features[bank + '_first'] = first
            features[bank + '_second'] = second
            features[bank + '_margin'] = second - other
        frames = []
        for group, pos in base.groupby(base, sort=False).indices.items():
            frame = pd.DataFrame(dict(group=group, candidate=names, refs=counts, photos=len(pos)))
            for key, values in features.items():
                sample = values[pos, :]
                frame[key + '_mean'] = sample.mean(axis=0)
                frame[key + '_lower'] = np.quantile(sample, .25, axis=0)
            if labelled:
                truth = self.names.loc[query[pos]].value_counts()
                frame['correct'] = truth.reindex(names, fill_value=0).to_numpy()
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)


def contexts():
    bank = pd.read_csv(DEST / 'episodes.csv').set_index('image_id')
    populations = {k: group.index for k, group in bank.groupby('development_set')}
    assert set(META.identity.loc[populations['cal']]).isdisjoint(META.identity.loc[populations['train']])
    labelled = META.index[META.dataset.eq('LynxID2025') & META.split.eq('train')]
    known = pd.Index(sorted(META.identity.loc[labelled].unique()))
    # A single random split of identities lets the same unknown animal stay unknown across panels.
    hidden = np.array_split(np.random.default_rng(156).permutation(known), 2)
    result = {}
    bases = {p.stem.removesuffix('_parents'): pd.read_csv(p).set_index('image_id').parent135
             for p in sorted(DEST.glob('*_parents.csv'))}
    assert len(bases) == 8
    for role, base in both.paths().items():
        if role not in ('cal', 'train'):
            bases[role] = pd.read_csv(both.DEST / f'{role}_predictions.csv').set_index('image_id').parent135.loc[base.index]
    for role, base in bases.items():
        ref = labelled
        if role.startswith('train_'):
            ref = populations['train']
        elif role.startswith('cal_'):
            ref = populations['train'].union(populations['cal'])
        elif role != 'test':
            assert not set(META.identity.loc[base.index]).intersection(META.identity.loc[bank.index])
        ref = ref.difference(base.index)
        for scenario, missing in zip(SCENARIOS, ([], *hidden), strict=True):
            reduced = ref[~META.identity.loc[ref].isin(missing)]
            result[role, scenario] = base, reduced
        if role != 'test' and not role.startswith(('train_', 'cal_')):
            distractors = ref[~META.identity.loc[ref].isin(META.identity.loc[base.index])]
            result[role, 'absent'] = base, distractors
    return result


def group_model(training):
    columns = [k for k in training if k.endswith(('_mean', '_lower'))]
    x = training[columns]
    fraction = (training.correct / training.photos).to_numpy()
    features = pd.concat([x, x], ignore_index=True)
    target = np.repeat([1, 0], len(x))
    weights = np.r_[fraction, 1 - fraction]
    keep = weights > 0
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500))
    model.fit(features.loc[keep], target[keep], standardscaler__sample_weight=weights[keep],
              logisticregression__sample_weight=weights[keep])
    return model, columns


def top_votes(rows, model, columns):
    rows = rows.assign(score=model.predict_proba(rows[columns])[:, 1])
    top = rows.loc[rows.groupby('group', sort=False).score.idxmax()].copy()
    tied = rows.score.eq(rows.groupby('group').score.transform('max')).groupby(rows.group).sum().gt(1)
    top['usable'] = (top.refs >= 2) & ~top.group.map(tied)
    return top.set_index('group')


def merge(base, votes, threshold, labelled, oracle=False):
    if oracle:
        accepted = votes[(votes.refs >= 2) & (votes.correct == votes.photos)].set_index('group')
    else:
        accepted = votes[votes.usable & votes.score.ge(threshold)]
    named = base.map(accepted.candidate)
    new = named.fillna('group_' + base.astype(str))
    y = META.identity.loc[base.index].to_numpy() if labelled else None
    metrics = audit(base.to_numpy(), new.to_numpy(), y)
    assert metrics['removed'] == 0
    if labelled:
        metrics['delta'] = metrics['ari'] - adjusted_rand_score(y, base)
        metrics['right_names'] = int(accepted.correct.sum())
    metrics['named_photos'] = int(accepted.photos.sum())
    metrics['named_groups'] = len(accepted)
    return new, metrics


def changed_pairs(base, new):
    a, b = np.triu_indices(len(base), 1)
    old, updated = base.to_numpy(), new.to_numpy()
    keep = (old[a] != old[b]) & (updated[a] == updated[b])
    left, right = base.index.to_numpy()[a[keep]], base.index.to_numpy()[b[keep]]
    return pd.DataFrame(dict(a=np.minimum(left, right), b=np.maximum(left, right)))


def calibration(cases, votes):
    rows = []
    for threshold in CUTS:
        blocks, links = [], []
        for (role, scenario), top in votes.items():
            if not role.startswith('cal_'):
                continue
            base = cases[role, scenario][0]
            new, metrics = merge(base, top, threshold, True)
            blocks.append(dict(panel=role, scenario=scenario, **metrics))
            links.append(changed_pairs(base, new))
        data = pd.DataFrame(blocks)
        pairs = pd.concat(links).drop_duplicates()
        a = META.identity.loc[pairs.a].to_numpy()
        b = META.identity.loc[pairs.b].to_numpy()
        purity = data.right_names.sum() / max(1, data.named_photos.sum())
        accuracy = (a == b).mean() if len(a) else 0
        animals = len(set(a[a == b]))
        minimum = data.groupby('scenario').delta.mean().min()
        rows.append(dict(cut=threshold, pairs=len(a), correct=int((a == b).sum()), animals=animals,
                         accuracy=accuracy, purity=purity, min_scenario=minimum,
                         eligible=accuracy >= .95 and purity >= .95 and animals >= 3 and minimum >= 0))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / 'calibration.csv', index=False)
    options = table[table.eligible].cut
    return float(options.min()) if len(options) else 1.01


def main():
    gallery = Gallery()
    cases, raw = contexts(), {}
    inventory = []
    for (role, scenario), (base, refs) in cases.items():
        frame = gallery.features(base, refs, labelled=role != 'test')
        raw[role, scenario] = frame
        inventory.append(dict(panel=role, scenario=scenario, photos=len(base), groups=base.nunique(), refs=len(refs),
                              names=META.identity.loc[refs].nunique()))
        print(role, scenario, flush=True)
    pd.DataFrame(inventory).to_csv(DEST / 'inventory.csv', index=False)
    training = pd.concat([x for (k, _), x in raw.items() if k.startswith('train_')], ignore_index=True)
    model, columns = group_model(training)
    joblib.dump((model, columns), DEST / 'group_model.joblib')
    votes = {key: top_votes(x, model, columns) for key, x in raw.items()}
    pd.concat([v.reset_index().assign(panel=k, scenario=s) for (k, s), v in votes.items()]).to_csv(
        DEST / 'votes.csv.gz', index=False)
    threshold = calibration(cases, votes)
    results, logs, pred = [], [], {}
    for (role, scenario), (base, refs) in cases.items():
        if role.startswith('train_'):
            continue
        if role not in pred:
            pred[role] = base.to_frame('parent135')
        for method in ('calibrated', 'fixed', 'oracle'):
            if method == 'oracle' and role == 'test':
                continue
            oracle = method == 'oracle'
            ballots = raw[role, scenario] if oracle else votes[role, scenario]
            cut = threshold if method == 'calibrated' else .95
            new, info = merge(base, ballots, cut, role != 'test', oracle)
            pred[role][scenario + '_' + method] = new
            results.append(dict(panel=role, scenario=scenario, method=method, **info))
            if not oracle:
                links = changed_pairs(base, new)
                if role != 'test':
                    links['same'] = META.identity.loc[links.a].to_numpy() == META.identity.loc[links.b].to_numpy()
                logs.append(links.assign(panel=role, scenario=scenario, method=method))
    for role, predictions in pred.items():
        predictions.to_csv(DEST / f'{role}_predictions.csv')
    pd.concat(logs, ignore_index=True).to_csv(DEST / 'added_pairs.csv.gz', index=False)
    frame = pd.DataFrame(results)
    frame.to_csv(DEST / 'evaluation.csv', index=False)
    main_rows = frame[frame.method == 'calibrated'].pivot(index='panel', columns='scenario', values='delta')
    full = main_rows.loc[['mixed', 'full_capped'], 'full']
    ab = main_rows.loc[['panel_a', 'panel_b'], 'full'].mean()
    partial = main_rows.loc[['mixed', 'full_capped', 'panel_a', 'panel_b'], ['half_a', 'half_b']]
    changes = int(frame.query("method=='calibrated' and panel=='test' and scenario=='full'").added.iloc[0])
    passes = (full > 0).all() and ab > 0 and partial.min().min() >= 0 and partial.max().max() > 0 and changes > 0
    (DEST / 'decision.json').write_text(json.dumps(dict(threshold=threshold, transfer=bool(passes), test_added=changes), indent=2) + '\n')
    print(main_rows.to_string(), flush=True)


if __name__ == '__main__':
    main()
