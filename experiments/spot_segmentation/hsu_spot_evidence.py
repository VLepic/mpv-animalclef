"""Audit whether learned spots complement the original HSU salamander partition."""

import json

import cv2
import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import SALAMANDER
from experiments.hsu_reproduction.stage_a import neighbor_mask
from experiments.spot_segmentation.gallery_cascade import (
    ABLATION,
    masks,
)
from experiments.spot_segmentation.gallery_cascade import (
    OUT as CASCADE,
)
from experiments.spot_segmentation.learn_spots import (
    OUT as LEARNED,
)
from experiments.spot_segmentation.learn_spots import (
    SpotEncoder,
    encode,
    score_candidates,
)
from experiments.spot_segmentation.matching import D_ARCHIVE, D_SCORES, archive_rows
from experiments.spot_segmentation.patches import single_patches
from experiments.spot_segmentation.pilot import HERE, REFERENCE, reference_checks
from baseline.features import write_json

OUT = HERE / "runs" / "hsu_spot_evidence"
FEATURES = ("miew", "log_method_d")
VIEWS = ("top", "right")
MAX_FALSE_TUNING = 1
MAX_MERGED_SIZE = 8
MIN_COMPARABLE_SPOTS = 5
WEAK_D_LIMIT = 24


def candidates_for_split(rows, d_counts, vectors, role):
    """Use the same candidate rule on both splits, including all old HSU bridges."""
    n = len(rows)
    cosine = vectors @ vectors.T
    views = rows.orientation.to_numpy()
    supported = (views[:, None] == views[None, :]) & np.isin(views, VIEWS)[:, None]
    closer = neighbor_mask(np.where(supported, cosine, -np.inf), 20)
    eligible = supported & (closer | closer.T | (d_counts >= 8))
    labels = rows.F.to_numpy()
    existing = (
        (labels[:, None] == labels[None, :]) & supported
        if role == "holdout"
        else np.zeros((n, n), bool)
    )
    left, right = np.where(np.triu(eligible | existing, 1))
    identities = rows.identity.to_numpy()
    return pd.DataFrame(
        {
            "query": rows.index.to_numpy()[left],
            "candidate": rows.index.to_numpy()[right],
            "image_a": rows.image_id.to_numpy()[left],
            "image_b": rows.image_id.to_numpy()[right],
            "role": role,
            "view": views[left],
            "truth": identities[left] == identities[right],
            "miew": cosine[left, right],
            "method_d": d_counts[left, right],
            "log_method_d": np.log1p(d_counts[left, right]),
            "hsu_joined": existing[left, right],
            "retrieved": eligible[left, right],
        }
    )


def fit_probabilities(pairs):
    """Learn view-specific weights on tuning and a predeclared false-edge budget."""
    rules = {}
    for view, subset in pairs.groupby("view"):
        selection = subset[subset.role.eq("tuning")]
        rules[view] = {}
        for name, features in (
            ("d_miew", FEATURES),
            ("d_miew_spots", (*FEATURES, "spot")),
        ):
            model = make_pipeline(
                StandardScaler(), LogisticRegression(class_weight="balanced")
            )
            model.fit(selection[list(features)], selection.truth)
            values = model.predict_proba(subset[list(features)])[:, 1]
            negative = values[subset.role.eq("tuning") & ~subset.truth]
            threshold = float(
                np.nextafter(np.sort(negative)[::-1][MAX_FALSE_TUNING], np.inf)
            )
            pairs.loc[subset.index, name] = values
            pairs.loc[subset.index, f"{name}_accept"] = values >= threshold
            rules[view][name] = {
                "threshold": threshold,
                "features": list(features),
                "standardized_coefficients": model[-1].coef_[0].tolist(),
            }
    return rules


def pair_results(pairs):
    known = pairs[pairs.role.eq("holdout")]
    return {
        key: score_table(group)
        for key, group in {
            "retrieved_between_hsu_clusters": known[
                known.retrieved & ~known.hsu_joined
            ],
            "within_hsu_clusters": known[known.hsu_joined],
            "within_hsu_without_strong_d_score": known[
                known.hsu_joined & (known.method_d < WEAK_D_LIMIT)
            ],
            "top_between": known[
                known.retrieved & ~known.hsu_joined & known.view.eq("top")
            ],
            "right_between": known[
                known.retrieved & ~known.hsu_joined & known.view.eq("right")
            ],
        }.items()
    }


def score_table(rows):
    y = rows.truth.to_numpy()
    measures = {}
    for method in ("method_d", "miew", "spot", "d_miew", "d_miew_spots"):
        values = {
            "ap": float(average_precision_score(y, rows[method])) if y.any() else None
        }
        if f"{method}_accept" in rows:
            predicted = rows[f"{method}_accept"].eq(True).to_numpy()
            values.update(tp=int((predicted & y).sum()), fp=int((predicted & ~y).sum()))
        measures[method] = values
    return {
        "pairs": len(rows),
        "true_pairs": int(y.sum()),
        "scores": measures,
    }


def add_merges(rows, pairs, method):
    """One disjoint merge per original HSU group, with full pairwise assent."""
    original = rows.F
    photo_groups = {label: set(group.index) for label, group in rows.groupby("F")}
    view_counts = rows.groupby("F").orientation.nunique()
    by_cluster = {}
    positives = pairs[
        pairs.role.eq("holdout")
        & pairs[f"{method}_accept"].eq(True)
        & ~pairs.hsu_joined
    ]
    for edge in positives.itertuples():
        u, v = sorted((original[edge.query], original[edge.candidate]))
        if view_counts[u] == view_counts[v] == 1:
            by_cluster.setdefault((u, v), []).append(getattr(edge, method))
    proposals = []
    for (u, v), values in by_cluster.items():
        a, b = len(photo_groups[u]), len(photo_groups[v])
        if a + b <= MAX_MERGED_SIZE and len(values) == a * b:
            proposals.append((min(values), u, v))
    updated = original.copy()
    merged = set()
    for _, u, v in sorted(proposals, reverse=True):
        if u not in merged and v not in merged:
            updated.loc[list(photo_groups[v])] = u
            merged.update((u, v))
    return updated, len(merged) // 2


def reviewable_pairs(pairs):
    return pairs[
        pairs.spots_comparable & pairs.method_d.lt(WEAK_D_LIMIT) & pairs.spot.gt(0)
    ]


def split_at_thresholds(rows, pairs, field, thresholds):
    """Split same-view groups where the surviving pair evidence disconnects them."""
    reviewed = reviewable_pairs(pairs)
    low = reviewed[reviewed[field] < reviewed.view.map(thresholds)]
    veto = {tuple(sorted((p.query, p.candidate))) for p in low.itertuples()}
    updated = rows.F.copy()
    splits = 0
    for label, group in rows.groupby("F"):
        if group.orientation.nunique() != 1 or len(group) < 2:
            continue
        graph = nx.Graph()
        graph.add_nodes_from(group.index)
        ordered = sorted(group.index)
        graph.add_edges_from(
            (u, v)
            for i, u in enumerate(ordered)
            for v in ordered[i + 1 :]
            if (u, v) not in veto or rows.at[u, "d_cluster"] == rows.at[v, "d_cluster"]
        )
        components = list(nx.connected_components(graph))
        if len(components) > 1:
            splits += 1
            for n, component in enumerate(components):
                updated.loc[list(component)] = f"{label}_part{n}"
    return updated, splits, low


def split_with_veto(rows, pairs, field):
    """Review existing joins using a low tail of true tuning pairs."""
    reviewed = reviewable_pairs(pairs)
    thresholds = {}
    for view, selected in reviewed[reviewed.role.eq("tuning")].groupby("view"):
        pos = selected.loc[selected.truth, field].to_numpy()
        if len(pos) >= 2:
            # With strict <, no more than one positive tuning edge can fall below
            # the second-smallest true score for this view.
            thresholds[view] = float(np.partition(pos, 1)[1])
    holdout = pairs[pairs.role.eq("holdout") & pairs.hsu_joined]
    updated, splits, low = split_at_thresholds(rows, holdout, field, thresholds)
    return (
        updated,
        splits,
        thresholds,
        {
            "eligible_low_score_pairs": len(low),
            "true_in_low_score_pairs": int(low.truth.sum()),
        },
    )


def add_spot_evidence(data, pairs):
    active = np.union1d(pairs["query"], pairs["candidate"])
    spots = masks(data.loc[active])
    raw = {i: single_patches(s) for i, s in zip(active, spots, strict=True)}
    del spots
    model = SpotEncoder(1).cuda().eval()
    checkpoint = LEARNED / "single.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    learned = encode(model, raw, 1)
    pairs["spot"] = score_candidates(pairs, learned)
    enough_spots = {
        i: len(entry.points) >= MIN_COMPARABLE_SPOTS for i, entry in raw.items()
    }
    pairs["spots_comparable"] = pairs["query"].map(enough_spots) & pairs[
        "candidate"
    ].map(enough_spots)


def changed_pairs(before, after, identities):
    x, y = np.triu_indices(len(before), 1)
    old, new, truth = (
        s.to_numpy()[x] == s.to_numpy()[y] for s in (before, after, identities)
    )
    return {
        "correct_pairs_added": int((~old & new & truth).sum()),
        "incorrect_pairs_added": int((~old & new & ~truth).sum()),
        "correct_pairs_removed": int((old & ~new & truth).sum()),
        "incorrect_pairs_removed": int((old & ~new & ~truth).sum()),
    }


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    controls = reference_checks()
    data = pd.read_csv(ABLATION / "input_rows.csv", dtype=str).fillna("")
    ref = pd.read_csv(REFERENCE / "holdout.csv", dtype=str)
    hsu = ref[ref.identity.str.startswith(SALAMANDER)].set_index("image_id")
    held = data[data.image_id.isin(hsu.index)].copy()
    held["F"] = held.image_id.map(hsu.F)
    d_labels = pd.read_csv(ABLATION / "D_spots_local_holdout.csv", dtype=str).set_index(
        "image_id"
    )
    held["d_cluster"] = d_labels.loc[held.image_id, "cluster"].to_numpy()
    if (
        len(held) != 384
        or held.identity.tolist() != hsu.loc[held.image_id, "identity"].tolist()
    ):
        raise ValueError("Original HSU holdout and label manifest must agree")
    tune = data[data.role.eq("tuning")].assign(F="")
    with np.load(
        CASCADE / "embeddings" / SALAMANDER / "queries_miew_ft.npz", allow_pickle=False
    ) as saved:
        index = pd.Index(saved["image_ids"])
        if not index.is_unique:
            raise ValueError("Duplicate cached embedding IDs")
        v = saved["vectors"]
    _, d_indices = archive_rows(D_ARCHIVE, data)
    manifest = json.loads((D_SCORES / "manifest.json").read_text())
    tensor_manifest = json.loads((D_ARCHIVE / "manifest.json").read_text())
    if manifest["config"]["features"] != tensor_manifest["signature"]:
        raise ValueError("Archived D pair scores refer to different features")
    counts = np.load(D_SCORES / "scores.npy", mmap_mode="r")
    parts = []
    for role, rows in (("tuning", tune), ("holdout", held)):
        positions = index.get_indexer(rows.image_id)
        if (positions < 0).any():
            raise ValueError("Missing global embeddings")
        d = counts[np.ix_(d_indices[rows.index], d_indices[rows.index])]
        if not np.isfinite(d).all():
            raise ValueError("D scores need to cover the complete same-role matrix")
        parts.append(candidates_for_split(rows, d, v[positions], role))
    pairs = pd.concat(parts, ignore_index=True)
    add_spot_evidence(data, pairs)
    rules = fit_probabilities(pairs)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    report = {
        "reference": controls,
        "threshold_policy": {
            "max_tuning_false_per_view": MAX_FALSE_TUNING,
            "max_merged_size": MAX_MERGED_SIZE,
        },
        "rules_tuned_by_view": rules,
        "holdout_pairs": pair_results(pairs),
        "merge_ablation": {},
        "split_ablation": {},
    }
    results = held[["image_id", "identity", "orientation", "F"]].copy()
    for method in ("d_miew", "d_miew_spots"):
        refined, merges = add_merges(held, pairs, method)
        revised = ref.F.mask(
            ref.image_id.isin(held.image_id),
            ref.image_id.map(pd.Series(refined.to_numpy(), index=held.image_id)),
        )
        report["merge_ablation"][method] = {
            "merged_group_pairs": merges,
            "salamander_local_ari": float(adjusted_rand_score(held.identity, refined)),
            "combined_local_ari": float(adjusted_rand_score(ref.identity, revised)),
            **changed_pairs(held.F, refined, held.identity),
        }
        results[method] = refined
    for field in ("miew", "spot"):
        refined, splits, thresholds, inspected = split_with_veto(held, pairs, field)
        revised = ref.F.mask(
            ref.image_id.isin(held.image_id),
            ref.image_id.map(pd.Series(refined.to_numpy(), index=held.image_id)),
        )
        report["split_ablation"][field] = {
            "split_groups": splits,
            "thresholds_from_tuning": thresholds,
            "salamander_local_ari": float(adjusted_rand_score(held.identity, refined)),
            "combined_local_ari": float(adjusted_rand_score(ref.identity, revised)),
            **inspected,
            **changed_pairs(held.F, refined, held.identity),
        }
        results[f"split_{field}"] = refined
    results.to_csv(OUT / "holdout_partitions.csv", index=False)
    write_json(OUT / "metrics.json", report)
    for key, values in report["holdout_pairs"].items():
        print(key, values, flush=True)
    print("MERGE ABLATION", report["merge_ablation"], flush=True)
    print("SPLIT ABLATION", report["split_ablation"], flush=True)


if __name__ == "__main__":
    main()
