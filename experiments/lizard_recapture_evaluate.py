"""Calibrate and test rarity-weighted body correspondences against actual recaptures."""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_lizard_matching import OUTPUT, square_image
from experiments.run_hsu_lizard import article_edges, article_partition
from experiments.lizard_recapture_data import CACHE, DEST
from experiments.graphs import OUT

METHODS = ('geometry', 'rarity')
CUTS = (0.1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def masks_for(role, ids):
    results = []
    for key in ids:
        if role == 'test':
            mask = square_image(OUTPUT / 'crops/body_mask' / (key + '.png'), mask=True)
            mask = mask > 0
        else:
            mask = cv2.imread(str(CACHE / (key + '.png')), cv2.IMREAD_UNCHANGED)[:, :, 3] > 127
        y, x = np.where(mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        interior = cv2.erode(mask.astype('uint8'), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        bounds = np.array([x.min(), y.min()]), np.array([np.ptp(x) + 1, np.ptp(y) + 1])
        results.append((interior, bounds))
    return results


def geometric_support(left, right, weights, cells_left, cells_right):
    if len(left) < 4:
        return 0, 0.
    transform, accepted = cv2.estimateAffinePartial2D(
        left, right, method=cv2.RANSAC, ransacReprojThreshold=7., maxIters=1000, confidence=.995)
    if transform is None:
        return 0, 0.
    scale = np.linalg.norm(transform[:, 0])
    if not .45 <= scale <= 2.2:
        return 0, 0.
    keep = accepted.ravel().astype(bool)
    if keep.sum() < 4 or min(len(np.unique(cells_left[keep])), len(np.unique(cells_right[keep]))) < 3:
        return 0, 0.
    return int(keep.sum()), float(weights[keep].sum())


def feature_evidence(data, masks):
    pairs, triples, points = (data[key] for key in ('pairs', 'matches', 'keypoints'))
    freq = np.zeros(points.shape[:2], dtype='int32')
    endpoints = pairs[triples[:, 0]]
    for side in (0, 1):
        np.add.at(freq, (endpoints[:, side], triples[:, side + 1]), 1)
    # Each surviving LightGlue correspondence is a mutual match. Each other
    # photograph can contribute at most one observation to a point's frequency.
    n = len(points)
    assert freq.max() < n
    rarity = np.log((n + 1) / (freq + 1)) / np.log(n + 1)
    inside = np.zeros_like(freq, dtype=bool)
    cells = np.zeros_like(freq)
    for i, (mask, (origin, size)) in enumerate(masks):
        xy = points[i]
        x, y = np.clip(np.rint(xy).astype(int), 0, mask.shape[0] - 1).T
        inside[i] = mask[y, x] > 0
        gx, gy = np.clip(((xy - origin) / size * 4).astype(int), 0, 3).T
        cells[i] = gx + 4 * gy
    offsets = np.searchsorted(triples[:, 0], np.arange(len(pairs) + 1))
    result = np.zeros((len(pairs), 2))
    for row in np.flatnonzero(np.diff(offsets) >= 4):
        a, b = pairs[row]
        i, j = triples[offsets[row]:offsets[row+1], 1:].T
        ok = inside[a, i] & inside[b, j]
        i, j = i[ok], j[ok]
        weights = np.sqrt(rarity[a, i] * rarity[b, j])
        result[row] = geometric_support(points[a, i], points[b, j], weights, cells[a, i], cells[b, j])
    return result


def score_panel(role):
    origin = OUTPUT if role == 'test' else DEST / role
    values = {}
    for matcher in ('aliked', 'sift'):
        with np.load(origin / (matcher + '_matches.npz')) as data:
            if not values:
                indices = data['pairs']
                ids = data['image_ids']
                assert np.array_equal(indices, np.column_stack(np.triu_indices(len(ids), 1)))
                masks = masks_for(role, ids)
            assert np.array_equal(ids, data['image_ids']) and np.array_equal(indices, data['pairs'])
            evidence = feature_evidence(data, masks)
            values[matcher] = data['counts']
            for col, method in enumerate(METHODS):
                values[matcher + '_' + method] = evidence[:, col]
    frame = pd.DataFrame(values)
    frame['left'], frame['right'] = ids[indices].T
    edge = article_edges(frame.aliked, frame.sift).to_numpy()
    base = article_partition(len(ids), indices, edge)
    frame['hsu_edge'] = edge
    frame['hsu_pair'] = base[indices[:, 0]] == base[indices[:, 1]]
    if role == 'test':
        submitted = pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv', dtype=str).set_index('image_id')
        old = submitted.loc[ids, 'cluster'].to_numpy()
        assert np.array_equal(frame.hsu_pair, old[indices[:, 0]] == old[indices[:, 1]])
    for method in METHODS:
        a, b = frame['aliked_' + method], frame['sift_' + method]
        frame[method + '_add'] = np.sqrt(a * b)
        frame[method + '_prune'] = np.maximum(a, b)
    frame.to_csv(DEST / (role + '_evidence.csv.gz'), index=False)
    return ids, indices, base, frame


def partition(mode, cut, strength, frame, base, indices):
    if cut is None:
        return base.copy()
    if mode == 'prune':
        return article_partition(len(base), indices, frame.hsu_edge.to_numpy() & (strength >= cut))
    # Existing components have priority. All pairs across a proposed merger
    # must pass the selected threshold before complete linkage joins the parts.
    if cut > strength.max():
        return base.copy()
    top = strength.max() + 1.
    distances = top - np.where(frame.hsu_pair, top, strength)
    return fcluster(linkage(distances, method='complete'), top - cut, criterion='distance')


def measure(before, pred, indices, truth):
    a, b = indices.T
    old, new = before[a] == before[b], pred[a] == pred[b]
    added, removed = ~old & new, old & ~new
    stats = dict(groups=len(np.unique(pred)), pairs=int(new.sum()), added=int(added.sum()),
                 removed=int(removed.sum()))
    if truth is not None:
        same = truth[a] == truth[b]
        correct = (added & same) | (removed & ~same)
        touched = added | removed
        stats.update(ari=adjusted_rand_score(truth, pred), delta=adjusted_rand_score(truth, pred) -
                     adjusted_rand_score(truth, before), good=int(correct.sum()), bad=int(touched.sum()-correct.sum()),
                     helped=len(np.unique(truth[indices[correct]])), correct_pairs=int((new & same).sum()),
                     true_pairs=int(same.sum()))
    return stats


def leave_one_out(base, pred, truth):
    """Re-score fixed partitions after omitting each animal and all its photographs."""
    animals = np.unique(truth)
    if np.array_equal(base, pred):
        return dict(identities=len(animals), min_delta=0., median_delta=0., max_delta=0.)
    deltas = []
    for animal in animals:
        keep = truth != animal
        initial = adjusted_rand_score(truth[keep], base[keep])
        deltas.append(adjusted_rand_score(truth[keep], pred[keep]) - initial)
    return dict(identities=len(animals), min_delta=min(deltas), median_delta=np.median(deltas),
                max_delta=max(deltas))


def main(role):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(90)
    ids, indices, base, frame = score_panel(role)
    labels = pd.read_csv(DEST / 'photos.csv').set_index('image_id').identity
    truth = None if role == 'test' else labels.loc[ids].to_numpy()
    if truth is not None:
        assert measure(base, base, indices, truth)['true_pairs'] == 96
    _, sizes = np.unique(base, return_counts=True)
    geometry = frame.geometry_add > 0
    rows = []
    for selection, mask in [('all', np.ones(len(frame), dtype=bool)), ('hsu_edges', frame.hsu_edge),
                            ('hsu_pairs', frame.hsu_pair), ('outside', ~frame.hsu_pair)]:
        subset = frame.loc[mask]
        row = dict(selection=selection, pairs=len(subset), both_support=int(geometry[mask].sum()),
                   groups=len(sizes), singletons=int((sizes==1).sum()), largest=int(sizes.max()))
        if truth is not None:
            left, right = indices[mask].T
            row['true_pairs'] = int((truth[left] == truth[right]).sum())
        for field in ('aliked', 'sift', 'geometry_add', 'rarity_add'):
            row[field+'_median'] = subset[field].median()
            row[field+'_q95'] = subset[field].quantile(.95)
        rows.append(row)
    pd.DataFrame(rows).to_csv(DEST/(role+'_domain.csv'), index=False)
    if role == 'cal':
        rules, search = {}, []
        for method in METHODS:
            for mode in ('add', 'prune'):
                key = method + '_' + mode
                valid = []
                strength = frame[key].to_numpy()
                for cut in CUTS:
                    pred = partition(mode, cut, strength, frame, base, indices)
                    result = measure(base, pred, indices, truth)
                    search.append(dict(method=method, mode=mode, cut=cut, **result))
                    changes = result['good'] + result['bad']
                    if changes and result['good'] / changes >= .95 and result['helped'] >= 3 and result['delta'] > 0:
                        valid.append((result['delta'], -changes, cut if mode=='add' else -cut, cut))
                rules[key] = max(valid)[-1] if valid else None
        (DEST / 'rules.json').write_text(json.dumps(rules, indent=2) + '\n')
        pd.DataFrame(search).to_csv(DEST/'calibration.csv', index=False)
    else:
        rules = json.loads((DEST / 'rules.json').read_text())
    results = [dict(method='hsu', **measure(base, base, indices, truth))]
    predictions = pd.DataFrame({'image_id': ids, 'hsu': base})
    changes = []
    sensitivity = []
    for key, threshold in rules.items():
        mode = key.split('_')[1]
        pred = partition(mode, threshold, frame[key].to_numpy(), frame, base, indices)
        report = measure(base, pred, indices, truth)
        assert report['added' if mode=='prune' else 'removed'] == 0
        results.append(dict(method=key, cut=threshold, **report))
        left, right = indices.T
        touched = (base[left] == base[right]) != (pred[left] == pred[right])
        block = frame.loc[touched].copy()
        block['method'] = key
        if truth is not None:
            block['true_same'] = truth[left[touched]] == truth[right[touched]]
        changes.append(block)
        if truth is not None:
            sensitivity.append(dict(method=key, **leave_one_out(base, pred, truth)))
        predictions[key] = pred
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(DEST/(role+'_sensitivity.csv'), index=False)
    pd.concat(changes, ignore_index=True).to_csv(DEST/(role+'_changes.csv'), index=False)
    predictions.to_csv(DEST / (role + '_predictions.csv'), index=False)
    pd.DataFrame(results).to_csv(DEST / (role + '_evaluation.csv'), index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['cal', 'holdout', 'test'])
    main(parser.parse_args().role)
