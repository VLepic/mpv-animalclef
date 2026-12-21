"""Pair scoring and clustering rules for the local comparison studies."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.isotonic import IsotonicRegression


def group_tree(scores):
    if len(scores) < 2:
        return None
    distances = np.clip(1.0 - scores.astype("float64"), 0, 2)
    upper = np.triu_indices(len(scores), 1)
    return linkage(distances[upper], method="average")


def cut(tree, size, threshold):
    if tree is None:
        return np.ones(size, dtype=int)
    return fcluster(tree, 1 - threshold, criterion="distance")


def anchored_partition(size, accepted, predicted, rejected, tree, threshold):
    result = np.empty(size, dtype=object)
    result[accepted] = [f"known_{identity}" for identity in predicted[accepted]]
    result[rejected] = [f"new_{label}" for label in cut(tree, len(rejected), threshold)]
    return result


def identity_similarity(gallery, scores):
    names, inverse = np.unique(
        gallery.identity.to_numpy(dtype=str), return_inverse=True
    )
    per_id = np.column_stack(
        [scores[:, inverse == n].max(axis=1) for n in range(len(names))]
    )
    return names, per_id


def best_two(scores):
    winner = scores.argmax(axis=1)
    second = np.partition(scores, -2, axis=1)[:, -2]
    peak = scores[np.arange(len(scores)), winner]
    return winner, peak, peak - second


def populations(left, right):
    """0 denotes another view, 1 dorsal, 2 right, 3 dorsal–right."""
    group = np.zeros(np.broadcast_shapes(left.shape, right.shape), dtype="uint8")
    group[(left == "top") & (right == "top")] = 1
    group[(left == "right") & (right == "right")] = 2
    group[
        ((left == "top") & (right == "right")) | ((left == "right") & (right == "top"))
    ] = 3
    return group


def isotonic_tables(counts, truth, views):
    table_x = np.arange(257)
    global_model = IsotonicRegression(out_of_bounds="clip").fit(counts, truth)
    shared = global_model.predict(table_x)
    tables = np.repeat(shared[None, :], 4, axis=0)
    support = {}
    for group in (1, 2, 3):
        subset = views == group
        targets = truth[subset]
        support[group] = {"pairs": int(subset.sum()), "positive": int(targets.sum())}
        if targets.sum() >= 8 and not targets.all():
            model = IsotonicRegression(out_of_bounds="clip").fit(
                counts[subset], targets
            )
            tables[group] = model.predict(table_x)
    return shared, tables, support


def penalize_dense_neighbors(scores, k, strength, symmetric=False):
    """Discount photos that already have many high-scoring neighbors."""
    reference = scores.copy()
    if symmetric:
        np.fill_diagonal(reference, -np.inf)
    row = np.partition(reference, -k, axis=1)[:, -k:].mean(axis=1)
    col = row if symmetric else np.partition(reference, -k, axis=0)[-k:, :].mean(axis=0)
    return np.maximum(0, scores - strength * (row[:, None] + col[None, :]) / 2)


def reciprocal_overlap(block, neighbors):
    reference = block.copy()
    np.fill_diagonal(reference, -np.inf)
    order = np.argsort(-reference, kind="stable", axis=1)[:, :neighbors]
    graph = np.zeros(block.shape, dtype=bool)
    graph[np.arange(len(block))[:, None], order] = True
    graph &= reference > 0
    mutual = (graph & graph.T).astype("float32")
    common = mutual @ mutual.T
    sizes = mutual.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - common
    return common / np.maximum(1, union)


def group_identification(labels, per_identity, names, minimum, margin):
    _, membership = np.unique(labels, return_inverse=True)
    summed = np.zeros((membership.max() + 1, len(names)), dtype=per_identity.dtype)
    np.add.at(summed, membership, per_identity)
    average = summed / np.bincount(membership)[:, None]
    chosen, peak, gap = best_two(average)
    accept = (peak >= minimum) & (gap >= margin)
    names_for_group = np.where(
        accept,
        np.char.add("known_", names[chosen]),
        np.char.add("new_", np.arange(len(accept)).astype(str)),
    )
    return names_for_group[membership], accept[membership]


def two_hop_candidates(directed):
    """Compose stored geometric transforms through a directly matched image."""
    for neighbor_map in directed.values():
        for (first, into_first), (last, into_last) in combinations(
            sorted(neighbor_map.items()), 2
        ):
            yield first, last, into_last @ np.linalg.inv(into_first)
