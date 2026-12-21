"""Merge existing clusters only when two image encoders agree on a gallery identity."""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from experiments import graphs
from experiments.competition_graph import BASELINE
from experiments.lora_data import OUT, frame
from experiments.lora_train import validation_ids


def gallery_votes(query, gallery, identities):
    unique, counts = np.unique(identities, return_counts=True)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    scores = normalize(query) @ normalize(gallery[np.argsort(identities)]).T
    by_id = np.maximum.reduceat(scores, starts, axis=1)
    best = by_id.argmax(axis=1)
    top = np.partition(by_id, -2, axis=1)[:, -2:]
    return unique[best], np.c_[top[:, 1], top[:, 1] - top[:, 0]]


def confidence(miew, mega, calibration):
    labels, features = miew
    other, extras = mega
    raw = np.c_[features, extras]
    ranks = np.stack([np.searchsorted(np.sort(values), col, side='right') / len(values)
                      for values, col in zip(calibration.T, raw.T, strict=True)])
    return np.where(labels == other, ranks.min(axis=0), -1.0)


def calibrate(values, proposed, truth):
    for cut in np.unique(values[values >= 0]):
        mask = values >= cut
        if mask.sum() < 10:
            break
        correct = proposed[mask] == truth[mask]
        if correct.mean() >= .97 and len(set(proposed[mask])) >= 3:
            return float(cut), int(mask.sum()), int(correct.sum())
    return 2.0, 0, 0


def join_groups(base, labels, conf, cut):
    groups = {}
    for group in np.unique(base):
        members = np.flatnonzero(base == group)
        accepted = members[conf[members] >= cut]
        votes = np.unique(labels[accepted])
        if len(votes) == 1 and len(accepted) * 2 >= len(members):
            groups.setdefault(votes[0], []).append((group, members, conf[accepted].mean()))
    merged = base.copy()
    for candidates in groups.values():
        pairs = sorted(combinations(candidates, 2), key=lambda p: -min(p[0][2], p[1][2]))
        used = set()
        for (one, left, _), (two, right, _) in pairs:
            if one in used or two in used or len(left) * len(right) > 64:
                continue
            merged[right] = one
            used.update([one, two])
    return merged


def run(kind):
    source = OUT / kind
    dest = graphs.OUT / '61_lora_consensus' / kind
    dest.mkdir(exist_ok=True, parents=True)
    rows = frame(kind)
    cal = validation_ids(rows, kind)
    base = pd.read_csv(source / 'common_clusters.csv').set_index('image_id').frozen_base.astype(str)
    test = pd.read_csv(BASELINE).set_index('image_id').cluster
    test = test.loc[rows.index[rows.split.eq('test')]]
    gallery = rows.index[rows.role.eq('gallery')]
    species = graphs.NAMES[kind]
    bank = graphs.archives(species, 'miew_ft')
    with np.load(graphs.EMB / species / 'test_miew_ft.npz') as data:
        bank.update(zip(data['image_ids'].astype(int), data['vectors'], strict=True))
    splits = dict(cal=cal, common=base.index, test=test.index)
    truth = rows.loc[cal].identity.to_numpy()
    gallery_ids = rows.loc[gallery].identity.to_numpy()
    assert set(truth).isdisjoint(rows.loc[base.index].identity)
    g = np.stack([bank[i] for i in gallery])
    miew = {k: gallery_votes(np.stack([bank[i] for i in ids]), g, gallery_ids)
            for k, ids in splits.items()}
    records = []
    with np.load(source / 'vectors.npz') as packed:
        idx = pd.Index(packed['image_id'])
        assert idx.equals(rows.index)
        for name in ('frozen', 'adapted'):
            vec = packed[name]
            mega = {k: gallery_votes(vec[idx.get_indexer(ids)], vec[idx.get_indexer(gallery)], gallery_ids)
                    for k, ids in splits.items()}
            reference = np.c_[miew['cal'][1], mega['cal'][1]]
            conf = {k: confidence(miew[k], mega[k], reference) for k in splits}
            cut, accepted, correct = calibrate(conf['cal'], miew['cal'][0], truth)
            for part, original in [('common', base), ('test', test)]:
                before = original.to_numpy()
                pred = join_groups(before, miew[part][0], conf[part], cut)
                a, b = np.triu_indices(len(before), 1)
                existing = before[a] == before[b]
                same = pred[a] == pred[b]
                assert np.all(same[existing])
                added = same & ~existing
                report = dict(encoder=name, split=part, tuning_cut=cut, tuning_accepted=accepted,
                              tuning_correct=correct, accepted=int((conf[part] >= cut).sum()),
                              existing_pairs=int(existing.sum()), added_pairs=int(added.sum()))
                if part == 'common':
                    y = rows.loc[original.index].identity.to_numpy()
                    report.update(ari=adjusted_rand_score(y, pred), base_ari=adjusted_rand_score(y, before),
                                  correct_added=int((y[a[added]] == y[b[added]]).sum()))
                records.append(report)
                pd.Series(pred, index=original.index, name='cluster').to_csv(dest / f'{part}_{name}.csv')
    result = pd.DataFrame(records)
    result.to_csv(dest / 'evaluation.csv', index=False)
    scored = result.query("split == 'common'").set_index('encoder')
    row = scored.loc['adapted']
    test_row = result.query("split == 'test' and encoder == 'adapted'").iloc[0]
    selected = (row.ari >= row.base_ari + .002 and row.ari > scored.loc['frozen'].ari
                and 2 * row.correct_added > row.added_pairs and 0 < test_row.added_pairs <= .25 * test_row.existing_pairs)
    (dest / 'decision.json').write_text(json.dumps({'eligible': bool(selected)}, indent=2) + '\n')
    print(kind, result.to_string(index=False), bool(selected), flush=True)


if __name__ == '__main__':
    for kind in sys.argv[1:] or ('lynx', 'salamander', 'turtle'):
        run(kind)
