"""Stage A pair calibration, HDBSCAN and representative-image verification."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.isotonic import IsotonicRegression

from experiments.hsu_reproduction.data import (
    LIZARD,
    LYNX,
    OUTPUT,
    SALAMANDER,
    SEED,
    TURTLE,
)
from experiments.hsu_reproduction.local import calibration_rows

PRIMARY = {LYNX: "miew_ft", SALAMANDER: "miew_ft", TURTLE: "mega", LIZARD: "miew"}
MIN_SIZE = {LYNX: 15, SALAMANDER: 2, TURTLE: 4, LIZARD: 2}
REP_RULES = {
    LYNX: (0.05, 75),
    SALAMANDER: (0.10, 75),
    TURTLE: (0.10, 20),
    LIZARD: (0.10, 75),
}
REP_SHORTLIST = 16


def embeddings(kind, split, name, rows, *, destination=OUTPUT):
    path = destination / "embeddings" / kind / f"{split}_{name}.npz"
    with np.load(path, allow_pickle=False) as bundle:
        if bundle["image_ids"].tolist() != rows.image_id.tolist():
            raise ValueError(f"Embedding ID order changed for {path}")
        return bundle["vectors"]


def all_pairs(n):
    return np.column_stack(np.triu_indices(n, 1))


def cosine(x):
    return np.clip(x @ x.T, -1.0, 1.0)


def index_pairs(mask):
    return np.column_stack(np.where(np.triu(mask, 1)))


def neighbor_mask(scores, k):
    size = len(scores)
    if size <= 1:
        return np.zeros((size, size), dtype=bool)
    k = min(k, size - 1)
    ranked = scores.copy()
    np.fill_diagonal(ranked, -np.inf)
    top = np.argpartition(ranked, kth=size - k, axis=1)[:, -k:]
    output = np.zeros_like(ranked, dtype=bool)
    output[np.arange(size)[:, None], top] = True
    return output


def canonical(labels):
    return np.unique(labels, return_inverse=True)[1]


def density_clusters(scores, size, method="eom"):
    distance = (1 - np.clip(scores, -1, 1)).astype(np.float32)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    labels = HDBSCAN(
        metric="precomputed",
        min_cluster_size=size,
        min_samples=1,
        cluster_selection_method=method,
        copy=True,
    ).fit_predict(distance)
    outliers = labels < 0
    labels[outliers] = np.arange(np.count_nonzero(outliers)) + labels.max() + 1
    return canonical(labels)


def groups(labels):
    result = defaultdict(list)
    for index, label in enumerate(labels):
        result[int(label)].append(index)
    return {name: np.asarray(indices) for name, indices in result.items()}


def join(labels, proposals, *, cap=None, gain=None, limit=None):
    """Apply image-pair proposals, maintaining component sizes across merges."""
    labels = canonical(labels)
    sizes = np.bincount(labels)
    parent = np.arange(len(sizes))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    merged = 0
    for left, right, _ in sorted(
        proposals, key=lambda edge: (-edge[2], edge[0], edge[1])
    ):
        a, b = root(labels[left]), root(labels[right])
        size = int(sizes[a] + sizes[b])
        if (
            a == b
            or (cap is not None and size > cap)
            or (gain is not None and sizes[a] * sizes[b] > gain)
        ):
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] = size
        merged += 1
        if limit is not None and merged >= limit:
            break
    return canonical(np.array([root(label) for label in labels]))


def group_pairs(labels, pairs):
    result = defaultdict(list)
    for index, (left, right) in enumerate(pairs):
        a, b = sorted((int(labels[left]), int(labels[right])))
        if a != b:
            result[(a, b)].append(index)
    return result


def fit_calibrations(
    kind, gallery, local, *, sample=None, full_global=False, primary_root=OUTPUT
):
    names = (PRIMARY[kind], "dino")
    identities = gallery.identity.to_numpy()
    pairs = all_pairs(len(gallery))
    if full_global:
        left, right = pairs.T
    else:
        keep = min(len(pairs), 250_000)
        chosen = np.random.default_rng(SEED).choice(
            len(pairs), size=keep, replace=False
        )
        left, right = pairs[chosen].T
    target = identities[left] == identities[right]
    result = {}
    for name in names:
        root = primary_root if name == PRIMARY[kind] else OUTPUT
        vectors = embeddings(kind, "gallery", name, gallery, destination=root)
        if full_global:
            scores = cosine(vectors)[left, right]
        else:
            scores = np.empty(len(left), dtype=np.float32)
            for start in range(0, len(left), 8192):
                block = slice(start, start + 8192)
                scores[block] = np.einsum(
                    "ij,ij->i", vectors[left[block]], vectors[right[block]]
                )
        result[name] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            scores, target
        )
    if sample is None:
        sample = calibration_rows(gallery)
    pairs = all_pairs(len(sample))
    ids = sample.identity.to_numpy()
    result["sift"] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        local.counts(pairs), ids[pairs[:, 0]] == ids[pairs[:, 1]]
    )
    return result


def probability(calibrator, matrix):
    return (
        calibrator.predict(matrix.reshape(-1)).reshape(matrix.shape).astype(np.float32)
    )


def representative_proposals(kind, features, labels, local, *, shortlist=REP_SHORTLIST):
    cluster_members = groups(labels)
    names = list(cluster_members)
    centers = np.stack([features[cluster_members[name]].mean(axis=0) for name in names])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(1e-12)
    nearest = [
        members[np.argsort(-(features[members] @ center))[:3]]
        for members, center in zip(cluster_members.values(), centers, strict=True)
    ]
    similarities = cosine(centers)
    minimum_cosine, minimum_sift = REP_RULES[kind]
    eligible = similarities > minimum_cosine
    if shortlist is not None:
        top = neighbor_mask(similarities, shortlist)
        eligible &= top | top.T
    candidates = index_pairs(eligible)
    pairs = np.array(
        [
            (int(i), int(j))
            for a, b in candidates
            for i in nearest[a]
            for j in nearest[b]
        ],
        dtype=int,
    ).reshape(-1, 2)
    counts = local.counts(pairs)
    return [
        (int(i), int(j), int(score))
        for (i, j), score in zip(pairs, counts, strict=True)
        if score > minimum_sift
    ]


def representative_merge(kind, features, labels, local, *, shortlist=REP_SHORTLIST):
    return join(labels, representative_proposals(kind, features, labels, local, shortlist=shortlist))


def stage_a(
    kind,
    split,
    rows,
    local,
    calibrators,
    shortlist,
    *,
    reciprocal_weight=0.0,
    local_support_only=False,
    skip_representatives=False,
    primary_root=OUTPUT,
    feature_root=OUTPUT,
    centroid_shortlist=REP_SHORTLIST,
):
    primary = embeddings(kind, split, PRIMARY[kind], rows, destination=primary_root)
    dino = embeddings(kind, split, "dino", rows, destination=feature_root)
    first, second = cosine(primary), cosine(dino)
    if kind == LIZARD:
        fusion = ((first + second) / 2).clip(0, 1)
    else:
        fusion = (
            probability(calibrators[PRIMARY[kind]], first)
            + probability(calibrators["dino"], second)
        ) / 2
        top = neighbor_mask(fusion, shortlist)
        pairs = index_pairs(top | top.T)
        left, right = pairs.T
        values = calibrators["sift"].predict(local.counts(pairs))
        global_values = fusion[left, right]
        fused_values = (global_values + values) / 2
        if local_support_only:
            fused_values = np.maximum(global_values, fused_values)
        fusion[left, right] = fused_values
        fusion[right, left] = fusion[left, right]
    np.fill_diagonal(fusion, 1)
    if reciprocal_weight:
        from experiments.decision_rules import reciprocal_overlap

        fusion = (
            1 - reciprocal_weight
        ) * fusion + reciprocal_weight * reciprocal_overlap(fusion, 20)
    initial = density_clusters(fusion, MIN_SIZE[kind])
    if skip_representatives:
        return initial, initial, fusion
    centroids = embeddings(kind, split, "mega", rows) if kind == LIZARD else primary
    labels = representative_merge(
        kind, centroids, initial, local, shortlist=centroid_shortlist
    )
    return initial, labels, fusion
