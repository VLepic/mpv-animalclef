"""Confirm that belly spots agree after the local matches register two images."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_lizard_local import (
    BASELINE,
    DATA_ROOT,
    DATASET,
    OUTPUT,
    PRIMARY_THRESHOLD,
    PaddedLightGlue,
    file_hash,
    geometry,
    merge_export,
    point_matches,
    quantify,
    read_metadata,
    within_body,
    write_json,
)

SCORE_CUTOFF = 0.50


def dark_pattern(crops, image_id):
    grey = cv2.imread(str(crops / "body" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(
        str(crops / "body_mask" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE
    )
    scale = 512 / max(grey.shape)
    size = round(grey.shape[1] * scale), round(grey.shape[0] * scale)
    grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype("float32") / 255
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    return spot_pattern(grey, mask)


def spot_pattern(grey, mask):
    # Subtract low-frequency lighting and suppress texture at the scale of a
    # single scale. Restrict the comparison to well inside the body silhouette.
    fine = cv2.GaussianBlur(grey, (0, 0), 2.3)
    broad = cv2.GaussianBlur(grey, (0, 0), 10.0)
    pattern = np.maximum(broad - fine, 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    safe = cv2.erode(
        mask.astype("uint8"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    pattern[~safe.astype(bool)] = 0
    return pattern, safe


def spot_agreement(first, second, matrix):
    a, mask_a = first
    b, mask_b = second
    size = b.shape[1], b.shape[0]
    warped = cv2.warpAffine(a, matrix, size, flags=cv2.INTER_LINEAR)
    shared = (cv2.warpAffine(mask_a, matrix, size, flags=cv2.INTER_NEAREST) > 0) & (
        mask_b > 0
    )
    overlap = float(
        shared.sum()
        / max(1, min(mask_b.sum(), mask_a.sum() * np.linalg.det(matrix[:, :2])))
    )
    if overlap < 0.28:
        return 0.0, overlap
    x, y = warped[shared], b[shared]
    return float((x @ y) / max(1e-8, np.linalg.norm(x) * np.linalg.norm(y))), overlap


def main():
    from lightglue import LightGlue

    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    metadata, sample = read_metadata(DATA_ROOT)
    rows = metadata[metadata.dataset.eq(DATASET)].reset_index(drop=True)
    ids = rows.image_id.tolist()
    l, r = np.triu_indices(len(ids), 1)
    scores = pd.read_csv(
        OUTPUT / "pair_scores.csv", dtype={"left": "string", "right": "string"}
    )
    if (
        scores.left.tolist() != rows.image_id.iloc[l].tolist()
        or scores.right.tolist() != rows.image_id.iloc[r].tolist()
    ):
        raise ValueError("Lizard pair order changed")
    crops = OUTPUT / "crops"
    features = next((OUTPUT / "body/local_features").glob("*/manifest.json"))
    if json.loads(features.read_text())["config"]["image_ids"] != ids:
        raise ValueError("ALIKED image order changed")
    arrays = {
        name: np.load(features.parent / f"{name}.npy", mmap_mode="r")
        for name in ("descriptors", "keypoints", "counts", "sizes")
    }
    arrays = within_body(
        arrays, [crops / "body_mask" / f"{image_id}.png" for image_id in ids]
    )
    model = LightGlue(
        features="aliked", depth_confidence=-1, width_confidence=-1, flash=False
    )
    engine = PaddedLightGlue(arrays, model=model, amp=False, flash=False)
    trial = np.flatnonzero(scores.body_verified.to_numpy() >= PRIMARY_THRESHOLD)
    if not len(trial):
        raise ValueError("Expected at least one geometrically verified pair")
    pairs = np.column_stack((l[trial], r[trial]))
    matches = point_matches(engine, pairs)
    patterns = {i: dark_pattern(crops, ids[i]) for i in np.unique(pairs)}
    agreements = np.zeros(len(scores))
    results = []
    for i, (left, right) in enumerate(pairs):
        _, source, target = matches[matches[:, 0] == i].T
        inliers, _, matrix = geometry(
            arrays["keypoints"][left, source],
            arrays["keypoints"][right, target],
            arrays["sizes"][[left, right]],
        )
        if (
            matrix is None
            or abs(int(inliers.sum()) - int(scores.body_verified.iloc[trial[i]])) > 1
        ):
            raise ValueError("Recomputed geometry differs from the archived pair")
        agreement, overlap = spot_agreement(patterns[left], patterns[right], matrix)
        agreements[trial[i]] = agreement
        results.append(
            {
                "left": ids[left],
                "right": ids[right],
                "inliers": int(inliers.sum()),
                "spot_cosine": agreement,
                "overlap": overlap,
                **{f"m{i}{j}": float(matrix[i, j]) for i in range(2) for j in range(3)},
            }
        )
    pd.DataFrame(results).to_csv(OUTPUT / "spot_agreement.csv", index=False)

    comparisons = {}
    for cutoff in (0.42, SCORE_CUTOFF, 0.58):
        strength = np.where(agreements >= cutoff, scores.body_verified, 0)
        tree = linkage(512.0 - strength, method="complete")
        labels = fcluster(tree, t=512 - PRIMARY_THRESHOLD, criterion="distance")
        joined = labels[l] == labels[r]
        if np.any(joined & (strength < PRIMARY_THRESHOLD)):
            raise ValueError("A lizard cluster lacks direct spot support")
        comparisons[str(cutoff)] = {
            **quantify(labels),
            "novel_pairs_vs_baseline": int((joined & ~scores.baseline_joined).sum()),
            "pairs_passing_spot_check": int((agreements >= cutoff).sum()),
        }
        if cutoff == SCORE_CUTOFF:
            previous = pd.read_csv(BASELINE, dtype="string").fillna("")
            submission = merge_export(metadata, sample, previous, rows, labels)
            output = OUTPUT / "submission_spot_checked.csv"
            tmp = output.with_suffix(".tmp")
            submission.to_csv(tmp, index=False)
            if not pd.read_csv(tmp, dtype="string").equals(submission.astype("string")):
                raise ValueError("Spot-checked submission failed the CSV round trip")
            os.replace(tmp, output)
    write_json(
        OUTPUT / "spot_check_summary.json",
        {
            "cutoff": SCORE_CUTOFF,
            "geometrically_verified_pairs_checked": len(pairs),
            "comparison": comparisons,
            "candidate_sha256": file_hash(output),
        },
    )


if __name__ == "__main__":
    main()
