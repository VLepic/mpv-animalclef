"""Compare the HSU Lab lizard graph with registered belly-spot verification."""

from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.hsu_lizard_matching import (
    OUTPUT,
    SIDE,
    competition_rows,
    crop_signature,
    square_image,
)
from baseline.features import write_json
from lynx_experiments.local import file_hash
from tools.check_lizard_spots import SCORE_CUTOFF, spot_agreement, spot_pattern
from tools.run_lizard_local import (
    GEOMETRY,
    PRIMARY_THRESHOLD,
    geometry,
    merge_export,
    quantify,
)

BASE = ROOT / "experiments/competition/submission.csv"
BASE_HASH = "fd6ffe6378d39b0d48ea92e9c73fb233d3893625cb53df5d348170b354a6123a"
METHODS = ("aliked", "sift")
DIAGNOSTIC_PAIRS = (
    (15241, 15437),
    (15241, 15451),
    (15437, 15451),
    (15286, 15407),
    (15299, 15434),
)
MASK_EROSION_PX = 6


def load_matches(name, image_ids, pairs, signature):
    report = json.loads((OUTPUT / f"{name}_matches.json").read_text())
    if report["config"]["crop_signature"] != signature:
        raise ValueError(f"Mismatched {name} crops")
    with np.load(OUTPUT / f"{name}_matches.npz", allow_pickle=False) as data:
        if data["image_ids"].tolist() != image_ids or not np.array_equal(
            data["pairs"], pairs
        ):
            raise ValueError(f"Mismatched {name} pair order")
        matches = {key: data[key] for key in ("counts", "matches", "keypoints")}
    matches["offsets"] = np.searchsorted(
        matches["matches"][:, 0], np.arange(len(pairs) + 1)
    )
    return matches, report


def article_edges(aliked, sift):
    return (
        ((aliked >= 50) & (sift >= 20)) | ((aliked >= 45) & (sift >= 35)) | (sift >= 85)
    )


def article_partition(size, pairs, accepted):
    left, right = pairs[accepted].T
    adjacency = csr_matrix(
        (np.ones(len(left), dtype=bool), (left, right)), shape=(size, size)
    )
    return connected_components(adjacency, directed=False, return_labels=True)[1]


def body_regions(image_ids, indices):
    crops = OUTPUT / "crops"
    kernel_size = 2 * MASK_EROSION_PX + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    images = {}
    for index in indices:
        filename = f"{image_ids[index]}.png"
        rgb = square_image(crops / "body" / filename)
        mask = square_image(crops / "body_mask" / filename, mask=True) > 0
        safe = cv2.erode(
            mask.astype("uint8"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32") / 255
        images[index] = (safe.astype(bool), spot_pattern(grey, mask))
    return images


def inside(mask, points):
    coordinates = np.rint(points).astype(int)
    valid = np.all((coordinates >= 0) & (coordinates < SIDE), axis=1)
    x, y = coordinates[valid].T
    valid[valid] = mask[y, x]
    return valid


def verify_edges(frame, pairs, edge, matches_by_name, image_ids):
    indices = np.flatnonzero(edge)
    views = body_regions(image_ids, np.unique(pairs[indices]))
    scores = np.zeros(len(pairs), dtype=np.float64)
    sizes = np.full((2, 2), SIDE, dtype=np.float32)
    for name, matches in matches_by_name.items():
        fields = [
            f"{name}_{quantity}"
            for quantity in (
                "interior_matches",
                "inliers",
                "coverage",
                "spot_cosine",
                "overlap",
            )
        ]
        values = np.zeros((len(indices), len(fields)), dtype=np.float64)
        for row, index in enumerate(indices):
            left, right = pairs[index]
            start, end = matches["offsets"][index : index + 2]
            _, point0, point1 = matches["matches"][start:end].T
            points0 = matches["keypoints"][left, point0]
            points1 = matches["keypoints"][right, point1]
            mask0, pattern0 = views[left]
            mask1, pattern1 = views[right]
            retained = inside(mask0, points0) & inside(mask1, points1)
            inlier, coverage, transform = geometry(
                points0[retained], points1[retained], sizes
            )
            count = int(inlier.sum())
            total = int(retained.sum())
            values[row, :3] = (total, count, coverage)
            if (
                transform is not None
                and count >= PRIMARY_THRESHOLD
                and count >= GEOMETRY["min_inlier_fraction"] * total
                and coverage >= GEOMETRY["min_hull_fraction"]
            ):
                score, overlap = spot_agreement(pattern0, pattern1, transform)
                values[row, 3:] = (score, overlap)
                scores[index] = max(scores[index], score)
        frame.loc[indices, fields] = values
    return scores


def hybrid_partition(baseline_pairs, verified_scores):
    # Put the complete, previously validated clusters ahead of proposed edges.
    # Complete linkage then requires evidence for all pairs across a merge.
    strength = np.where(baseline_pairs, 2.0, np.clip(verified_scores, 0, 1))
    hierarchy = linkage(2.0 - strength, method="complete")
    return fcluster(hierarchy, t=2.0 - SCORE_CUTOFF, criterion="distance")


def pair_membership(labels, pairs):
    return labels[pairs[:, 0]] == labels[pairs[:, 1]]


def export(metadata, sample, baseline, rows, labels, name):
    result = merge_export(metadata, sample, baseline, rows, labels)
    path = OUTPUT / f"submission_lizard_{name}.csv"
    temporary = path.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(path)
    return {"file": str(path.relative_to(ROOT)), "sha256": file_hash(path)}


def run():
    start = time.monotonic()
    if file_hash(BASE) != BASE_HASH:
        raise ValueError("Expected the verified 0.43898 submission as baseline")
    metadata, sample, rows = competition_rows()
    image_ids = rows.image_id.tolist()
    baseline = pd.read_csv(BASE, dtype="string")
    base_labels = baseline.set_index("image_id").loc[image_ids, "cluster"].to_numpy()
    pairs = np.column_stack(np.triu_indices(len(rows), k=1))
    signature = crop_signature(image_ids)
    matches_and_reports = {
        name: load_matches(name, image_ids, pairs, signature) for name in METHODS
    }
    matches_by_name = {name: result[0] for name, result in matches_and_reports.items()}
    counts = {name: data["counts"] for name, data in matches_by_name.items()}
    edge = article_edges(**counts)
    old_pairs = pair_membership(base_labels, pairs)
    paper_labels = article_partition(len(rows), pairs, edge)
    audit = pd.DataFrame(
        {
            "left": rows.image_id.iloc[pairs[:, 0]].to_numpy(),
            "right": rows.image_id.iloc[pairs[:, 1]].to_numpy(),
            "aliked_matches": counts["aliked"],
            "sift_matches": counts["sift"],
            "article_edge": edge,
            "baseline_pair": old_pairs,
        }
    )
    scores = verify_edges(audit, pairs, edge, matches_by_name, image_ids)
    hybrid_labels = hybrid_partition(old_pairs, scores)
    audit["verified_spot_edge"] = scores >= SCORE_CUTOFF
    audit["article_pair"] = pair_membership(paper_labels, pairs)
    audit["hybrid_pair"] = pair_membership(hybrid_labels, pairs)
    if not audit.loc[audit.baseline_pair, "hybrid_pair"].all():
        raise ValueError("Hybrid lost a previously certified within-cluster pair")
    partitions = {
        "baseline": base_labels,
        "hsu": paper_labels,
        "hsu_spots": hybrid_labels,
    }
    comparison = []
    for name, labels in partitions.items():
        members = pair_membership(labels, pairs)
        comparison.append(
            {
                "variant": name,
                **quantify(labels),
                "retained_baseline_pairs": int((members & old_pairs).sum()),
                "additional_pairs": int((members & ~old_pairs).sum()),
            }
        )
    artifacts = {
        name: export(metadata, sample, baseline, rows, partitions[name], name)
        for name in ("hsu", "hsu_spots")
    }
    cluster_table = pd.DataFrame({"image_id": image_ids, **partitions})
    cluster_table.to_csv(OUTPUT / "clusters.csv", index=False)
    audit.to_csv(OUTPUT / "pair_scores.csv", index=False)
    pd.DataFrame(comparison).to_csv(OUTPUT / "comparison.csv", index=False)
    ids = [(str(left), str(right)) for left, right in DIAGNOSTIC_PAIRS]
    diagnostic = audit.loc[audit.set_index(["left", "right"]).index.isin(ids)].copy()
    diagnostic.to_csv(OUTPUT / "diagnostic_pairs.csv", index=False)
    metrics = {
        "paper": "https://ceur-ws.org/Vol-4283/paper327.pdf",
        "baseline_submission_ref": 58527761,
        "baseline_sha256": BASE_HASH,
        "crop_signature": signature,
        "matches": {name: result[1] for name, result in matches_and_reports.items()},
        "lizard_images": len(rows),
        "compared_pairs": len(pairs),
        "article_edges": int(edge.sum()),
        "edges_from_sift_rule_only": int((edge & (counts["aliked"] < 45)).sum()),
        "verified_spot_edges": int(audit.verified_spot_edge.sum()),
        "verified_additional_spot_edges": int(
            (audit.verified_spot_edge & ~old_pairs).sum()
        ),
        "spot_cutoff": SCORE_CUTOFF,
        "geometry": GEOMETRY,
        "mask_erosion_px": MASK_EROSION_PX,
        "partitions": comparison,
        "exports": artifacts,
        "seconds": time.monotonic() - start,
    }
    write_json(OUTPUT / "metrics.json", metrics)
    print(pd.DataFrame(comparison).to_string(index=False), flush=True)
    print(diagnostic.to_string(index=False), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    with (OUTPUT / "compare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
