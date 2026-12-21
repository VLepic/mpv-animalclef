"""Species-specific HSU Lab corrections B, C, D and F."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.hsu_lizard_matching import OUTPUT as LIZARD_MATCHES
from experiments.hsu_reproduction.stage_a import (
    all_pairs,
    canonical,
    cosine,
    density_clusters,
    group_pairs,
    groups,
    index_pairs,
    join,
    neighbor_mask,
)
from experiments.run_hsu_lizard import article_edges


def stage_b_proposals(rows, labels, primary, local, mirror, shortlist):
    sim = cosine(primary)
    top = neighbor_mask(sim, shortlist)
    orientations = rows.orientation.to_numpy()
    across = labels[:, None] != labels
    same = index_pairs(
        across
        & (top | top.T)
        & (orientations[:, None] == orientations)
        & (orientations[:, None] != "")
    )
    cross = index_pairs(
        across
        & (top | top.T)
        & (orientations[:, None] != orientations)
        & np.isin(orientations[:, None], ["left", "right"])
        & np.isin(orientations, ["left", "right"])
    )
    cross = np.where(
        (orientations[cross[:, 0]] == "right")[:, None], cross[:, ::-1], cross
    )
    same_count, cross_count = local.counts(same), mirror.counts(cross)
    edges = [
        (int(i), int(j), int(n))
        for (i, j), n in zip(same, same_count, strict=True)
        if n >= 75
    ]
    edges += [
        (int(i), int(j), int(n))
        for (i, j), n in zip(cross, cross_count, strict=True)
        if n >= 50
    ]
    return edges


def stage_b(rows, labels, primary, local, mirror, shortlist):
    return join(labels, stage_b_proposals(rows, labels, primary, local, mirror, shortlist), cap=80)


def stage_b_published(rows, labels, miew, flipped, local, mirror):
    orientations = rows.orientation.to_numpy()
    across = labels[:, None] != labels
    same = index_pairs(across & (orientations[:, None] == orientations))
    left = np.flatnonzero(orientations == "left")
    right = np.flatnonzero(orientations == "right")
    if len(left) and len(right):
        similarity = miew[left] @ flipped[right].T
        lr = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
        rl = np.argsort(-similarity, axis=0, kind="stable")[:5]
        a, b = np.where(across[np.ix_(left, right)])
        mutual = (lr[a] == b[:, None]).any(axis=1) & (rl[:, b].T == a[:, None]).any(
            axis=1
        )
        cross = np.column_stack((left[a[mutual]], right[b[mutual]]))
    else:
        cross = np.empty((0, 2), dtype=np.int64)
    sizes = np.bincount(labels)
    merges = []
    for order, pairs, count, minimum in (
        (0, cross, mirror.counts(cross), 50),
        (1, same, local.counts(same), 75),
    ):
        chosen = count >= minimum
        edges, scores = pairs[chosen], count[chosen]
        for (a, b), indices in group_pairs(labels, edges).items():
            values = scores[indices]
            i, j = edges[indices[0]]
            key = (
                order,
                -len(indices),
                -int(values.max()),
                -float(values.mean()),
                -int(sizes[a] * sizes[b]),
            )
            merges.append((key, int(i), int(j)))
    ranked = [(i, j, -rank) for rank, (_, i, j) in enumerate(sorted(merges))]
    return join(labels, ranked, cap=80)


def stage_c_salamander(rows, labels, miew, local, *, published=False):
    sim = cosine(miew)
    views = rows.orientation.to_numpy()
    same = views[:, None] == views
    top = neighbor_mask(np.where(same, sim, -np.inf), 30)
    if published:
        global_top = neighbor_mask(sim, 30)
        eligible = top & (global_top.T | (sim >= 0.42))
        active = eligible | eligible.T
    else:
        active = (top & top.T) | ((top | top.T) & (sim >= 0.42))
    candidates = index_pairs(
        same & (views[:, None] != "") & (labels[:, None] != labels) & active
    )
    counts = local.counts(candidates)
    scores = sim[candidates[:, 0], candidates[:, 1]]
    merges = []
    sizes = np.bincount(labels)
    for (a, b), indices in group_pairs(labels, candidates).items():
        lg = counts[indices]
        direct = ((lg >= 85) & (scores[indices] >= 0.30)).any()
        if published:
            direct = lg.max() >= 85 and scores[indices].max() >= 0.30
        repeated = len(indices) >= 2 and lg.mean() >= 55 and lg.max() >= 70
        if direct or repeated:
            i, j = candidates[indices[np.argmax(lg)]]
            if published:
                key = (
                    -int(lg.max()),
                    -len(indices),
                    -float(lg.mean()),
                    -float(scores[indices].max()),
                    int(sizes[a] * sizes[b]),
                )
                merges.append((key, int(i), int(j)))
            else:
                merges.append((int(i), int(j), int(lg.max())))
    if published:
        merges = [(i, j, -rank) for rank, (_, i, j) in enumerate(sorted(merges))]
    return join(labels, merges, cap=18, gain=80, limit=28)


def flip_similarity(original, mirror):
    cross = original @ mirror.T
    return np.maximum.reduce([cosine(original), cosine(mirror), cross, cross.T]).clip(
        -1, 1
    )


def stage_c_turtle(labels, original, similarity, local):
    top = neighbor_mask(similarity, 10)
    pairs = index_pairs(
        top & top.T & (similarity >= 0.35) & (labels[:, None] != labels)
    )
    matches = local.counts(pairs)
    use = matches >= 30
    pairs, matches = pairs[use], matches[use]
    orig = cosine(original)
    partitions = [
        density_clusters(orig, n, method)
        for n, method in ((3, "leaf"), (4, "leaf"), (5, "leaf"), (4, "eom"))
    ]
    members = groups(labels)
    proposals = []
    for (a, b), indices in group_pairs(labels, pairs).items():
        ratios = [
            (partition[members[a], None] == partition[members[b]]).mean()
            for partition in partitions
        ]
        links = pairs[indices]
        evidence = similarity[links[:, 0], links[:, 1]]
        amount = matches[indices]
        supported = (
            len(indices) >= 2
            or max(ratios) >= 0.4
            or len(members[a]) * len(members[b]) <= 25
        )
        if (
            min(ratios) > 0
            and amount.max() >= 45
            and evidence.max() >= 0.38
            and supported
        ):
            i, j = links[np.argmax(amount)]
            proposals.append((int(i), int(j), float(amount.max() + evidence.max())))
    return join(labels, proposals, cap=20, limit=20)


def lizard_evidence(rows):
    pairs = all_pairs(len(rows))
    matches = []
    for name in ("aliked", "sift"):
        with np.load(
            LIZARD_MATCHES / f"{name}_matches.npz", allow_pickle=False
        ) as archive:
            if archive[
                "image_ids"
            ].tolist() != rows.image_id.tolist() or not np.array_equal(
                archive["pairs"], pairs
            ):
                raise ValueError("Wrong locally recomputed lizard matrix")
            matches.append(archive["counts"])
    return pairs, matches[0], matches[1]


def stage_c_lizard(labels, pairs, aliked, sift):
    proposals = []
    for indices in group_pairs(labels, pairs).values():
        a, s = aliked[indices], sift[indices]
        if article_edges(a.max(), s.max()):
            i, j = pairs[indices[np.argmax(a)]]
            proposals.append((int(i), int(j), int(a.max()) + float(s.max()) / 1000))
    return join(labels, proposals, cap=16, limit=18)


def stage_d_lizard(rows, pairs, aliked, sift, spot_variant=False):
    if spot_variant:
        labels = pd.read_csv(
            LIZARD_MATCHES / "clusters.csv", dtype={"image_id": str}
        ).set_index("image_id")
        return canonical(labels.loc[rows.image_id, "hsu_spots"].to_numpy())
    selected = article_edges(aliked, sift)
    return join(np.arange(len(rows)), [(int(i), int(j), 1) for i, j in pairs[selected]])


def stage_f_turtle(rows, labels, similarity, local, *, selective_split=False):
    dates = rows.date.to_numpy()
    if selective_split:
        same_cluster = index_pairs(labels[:, None] == labels)
        count = local.counts(same_cluster)
        left, right = same_cluster.T
        retained = (
            (dates[left] == dates[right])
            | (similarity[left, right] >= 0.55)
            | (count >= 25)
        )
        seeds = join(
            np.arange(len(labels)),
            [(int(i), int(j), 1) for i, j in same_cluster[retained]],
        )
    else:
        # Published repository runtime: split a multi-date cluster by date.
        _, seeds = np.unique(
            np.column_stack([labels.astype(str), dates.astype(str)]),
            axis=0,
            return_inverse=True,
        )

    pairs = index_pairs((similarity >= 0.50) & (seeds[:, None] != seeds))
    partitions = groups(seeds)
    grouped = group_pairs(seeds, pairs)
    relevant = sorted(
        {
            i
            for (a, b), indices in grouped.items()
            if len(partitions[a]) * len(partitions[b]) <= 30
            for i in indices
        }
    )
    values = dict(zip(relevant, local.counts(pairs[relevant]), strict=True))
    merges = []
    for (a, b), indices in grouped.items():
        if len(partitions[a]) * len(partitions[b]) > 30:
            continue
        relations = pairs[indices]
        i, j = relations.T
        score = similarity[i, j]
        same_parent = (labels[i] == labels[j]).any()
        same_date = ((dates[i] != "") & (dates[i] == dates[j])).any()
        if (
            same_date
            or same_parent
            or max(values[k] for k in indices) >= 150
            or len(indices) >= 2
        ):
            left, right = relations[np.argmax(score)]
            merges.append((int(left), int(right), float(score.max())))
    return join(seeds, merges, cap=16, gain=30)
