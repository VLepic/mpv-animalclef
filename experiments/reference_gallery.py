"""Calibrate open-set gallery votes and test group merges on held-out photos."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments import graphs
from experiments.reference_bank import DEST

OLD = graphs.OUT / '60_species_lora'
PARENT = OLD / 'autonomous.csv'


def class_scores(vectors, rows, queries, refs):
    assert queries.is_unique and refs.is_unique and not len(queries.intersection(refs))
    labels = rows.loc[refs].identity.to_numpy()
    order = np.argsort(labels, kind='stable')
    names, counts = np.unique(labels, return_counts=True)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    g = rows.index.get_indexer(refs[order])
    q = rows.index.get_indexer(queries)
    return names, [np.maximum.reduceat(v[q] @ v[g].T, starts, axis=1) for v in vectors]


def hidden_labels(truth, seed, opposite=False):
    shuffled = np.random.default_rng(seed).permutation(np.unique(truth))
    return shuffled[len(shuffled)//2:] if opposite else shuffled[:len(shuffled)//2]


def candidates(scores, hidden):
    names, matrices = scores
    valid = ~np.isin(names, hidden)
    labels = names[valid]
    matrices = [m[:, valid] for m in matrices]
    n, k = matrices[0].shape
    assert k >= 2
    shortlist = np.zeros((n, k), bool)
    cols = []
    for m in matrices:
        best = np.argmax(m, axis=1)
        top = np.partition(m, -2, axis=1)[:, -2:]
        rival = np.broadcast_to(top[:, 1, None], m.shape).copy()
        rival[np.arange(n), best] = top[:, 0]
        cols.extend((m, m-rival))
        keep = min(5, k)
        near = np.argpartition(m, -keep, axis=1)[:, -keep:]
        np.put_along_axis(shortlist, near, True, axis=1)
    q, c = np.where(shortlist)
    return pd.DataFrame({'query': q, 'candidate': labels[c]}), np.column_stack([col[q, c] for col in cols]), labels


def best(frame, probabilities):
    result = frame.assign(prob=probabilities)
    return result.loc[result.groupby('query', sort=True).prob.idxmax()].sort_values('query').reset_index(drop=True)


def fit_rule(scores, truth):
    tables, features = [], []
    for part in range(2):
        frame, x, labels = candidates(scores, hidden_labels(truth, 621, bool(part)))
        q = frame['query'].to_numpy()
        frame['truth'] = truth[q]
        frame['present'] = np.isin(truth[q], labels)
        frame['query'] += part * len(truth)
        tables.append(frame)
        features.append(x)
    data = pd.concat(tables, ignore_index=True)
    x = np.concatenate(features)
    y = data.truth.eq(data.candidate).to_numpy()
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500))
    oof = np.zeros(len(data))
    for fit, valid in GroupKFold(n_splits=3).split(x, y, groups=data.truth):
        estimator.fit(x[fit], y[fit])
        oof[valid] = estimator.predict_proba(x[valid])[:, 1]
    votes = best(data, oof)
    ranked = votes.sort_values('prob', ascending=False)
    correct = ranked.truth.eq(ranked.candidate)
    eligible = ((correct.cumsum() / np.arange(1, len(ranked)+1) >= .98)
                & ((~ranked.present).cumsum() <= .02 * (~ranked.present).sum())
                & (correct.cumsum() >= 10))
    boundary = ~ranked.prob.duplicated(keep='last')
    cut = float(ranked.prob[eligible & boundary].min()) if (eligible & boundary).any() else 1.01
    return estimator.fit(x, y), cut, votes


def merged_groups(base, votes, cut):
    assigned = votes.candidate.to_numpy()
    accepted = votes.prob.to_numpy() >= cut
    result = base.to_numpy(dtype=object).copy()
    by_id = {}
    for group, members in base.groupby(base, sort=False).indices.items():
        good = members[accepted[members]]
        if not len(good) or len(good)*2 < len(members):
            continue
        identities = np.unique(assigned[good])
        if len(identities) == 1:
            by_id.setdefault(identities[0], []).append((group, members))
    for groups in by_id.values():
        if len(groups) >= 2:
            for _, members in groups[1:]:
                result[members] = groups[0][0]
    return result


def compare(base, result, votes, cut, truth=None, labels=None):
    a, b = np.triu_indices(len(base), 1)
    old = base.to_numpy()[a] == base.to_numpy()[b]
    new = result[a] == result[b]
    assert new[old].all()
    extra = new & ~old
    keep = votes.prob.to_numpy() >= cut
    stats = dict(images=len(base), before=base.nunique(), after=len(set(result)), accepted=int(keep.sum()),
                 new_pairs=int(extra.sum()), old_pairs=int(old.sum()))
    if truth is not None:
        is_right = truth[a[extra]] == truth[b[extra]]
        ar = adjusted_rand_score(truth, result)
        original = adjusted_rand_score(truth, base)
        stats.update(ari=ar, base_ari=original, delta=ar-original,
                     correct=int(is_right.sum()), beneficiaries=len(set(truth[a[extra]][is_right])),
                     present=int(np.isin(truth, labels).sum()),
                     incorrect_votes=int((votes.candidate.to_numpy()[keep] != truth[keep]).sum()))
    return stats


def run(kind):
    folder = DEST / kind
    rows = graphs.META[graphs.META.dataset.eq(graphs.NAMES[kind])]
    vectors = []
    for path, names in [(folder/'miew.npz', ['vectors']), (OLD/kind/'vectors.npz', ['frozen', 'adapted'])]:
        with np.load(path) as data:
            assert np.array_equal(data['image_id'], rows.index)
            vectors.extend(normalize(data[name]) for name in names)
    common = pd.read_csv(OLD/kind/'common_clusters.csv').set_index('image_id')
    base = common['adapted_corrected' if kind == 'turtle' else 'frozen_base'].astype(str)
    full = pd.read_csv(OLD/kind/'full_clusters.csv').set_index('image_id').adapted_direct.astype(str)
    split = pd.read_csv(OLD/kind/'split.csv').set_index('image_id')
    cal = split.index[split.used_for_selection]
    y = rows.loc[cal].identity.to_numpy()
    extra_ids = full.index[~full.index.isin(base.index) & ~rows.loc[full.index].identity.isin(y)]
    extra = full.loc[extra_ids]
    tests = pd.read_csv(PARENT).set_index('image_id').cluster.loc[rows.index[rows.split.eq('test')]]
    train = rows.index[rows.split.eq('train')]
    reserved = base.index.union(extra_ids)
    assert not set(rows.loc[reserved].identity).intersection(y)
    dev_refs = train.difference(cal.union(reserved))
    scores = class_scores(vectors, rows, cal, dev_refs)
    model, threshold, oof = fit_rule(scores, y)
    oof.to_csv(folder/'calibration.csv', index=False)
    out = []
    targets = {'common': base, 'test': tests}
    if kind != 'salamander' and len(extra) > 20:
        targets['extra'] = extra
    for part, original in targets.items():
        truth = None if part == 'test' else rows.loc[original.index].identity.to_numpy()
        for gallery in ('expanded', 'small'):
            refs = train if part == 'test' else train.difference(reserved)
            if gallery == 'small':
                refs = refs[rows.loc[refs].role.eq('gallery')]
            raw = class_scores(vectors, rows, original.index, refs)
            cases = {'all': []}
            if truth is not None:
                cases['unknown'] = np.unique(truth)
                for seed in range(4):
                    cases[f'mixed{seed}'] = hidden_labels(truth, 781+seed)
            for case, hidden in cases.items():
                frame, x, labels = candidates(raw, hidden)
                votes = best(frame, model.predict_proba(x)[:, 1])
                pred = merged_groups(original, votes, threshold)
                stats = compare(original, pred, votes, threshold, truth, labels)
                out.append(dict(split=part, gallery=gallery, scenario=case, refs=len(refs), **stats))
                if gallery == 'expanded':
                    saved = pd.DataFrame({'cluster': pred, 'base': original.to_numpy(),
                                          'gallery_id': votes.candidate, 'prob': votes.prob,
                                          'vote_used': votes.prob.ge(threshold)})
                    saved.index = original.index
                    saved.to_csv(folder/f'{part}_{case}.csv')
    table = pd.DataFrame(out)
    table.to_csv(folder/'evaluation.csv', index=False)
    mixed = table.query("split=='common' and gallery=='expanded'").loc[lambda t: t.scenario.str.startswith('mixed')]
    unknown = table.query("split=='common' and gallery=='expanded' and scenario=='unknown'").iloc[0]
    additional = table.query("split=='extra' and gallery=='expanded'").loc[lambda t:t.scenario.str.startswith('mixed')]
    forecast = table.query("split=='test' and gallery=='expanded'").iloc[0]
    d = dict(threshold=threshold, mean_mixed=float(mixed.delta.mean()), wins=int((mixed.delta>0).sum()),
             changed_precision=float(mixed.correct.sum()/max(1, mixed.new_pairs.sum())), unknown_delta=float(unknown.delta),
             extra_delta=float(additional.delta.mean()) if len(additional) else None,
             test_added=int(forecast.new_pairs))
    d['eligible'] = bool(d['mean_mixed']>=.002 and d['wins']>=3 and d['changed_precision']>.85
                         and d['unknown_delta']>=-.002 and (not len(additional) or d['extra_delta']>0) and d['test_added']>0)
    (folder/'decision.json').write_text(json.dumps(d, indent=2)+'\n')
    print(kind, d, flush=True)


if __name__ == '__main__':
    for animal in sys.argv[1:] or ('lynx', 'salamander', 'turtle'):
        run(animal)
