"""Apply the tuned spot veto to the original HSU competition submission."""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.data import DATA, SALAMANDER
from experiments.hsu_reproduction.run import csv_atomic
from experiments.spot_segmentation.hsu_spot_evidence import (
    ABLATION,
    LEARNED,
    OUT,
    REFERENCE,
    VIEWS,
    add_spot_evidence,
    split_at_thresholds,
)
from experiments.spot_segmentation.matching import D_ARCHIVE, archive_rows
from baseline.features import read_metadata, write_json
from salamander.submission import merge_only_salamanders

DEST = OUT / "competition"
SUBMISSION = DEST / "submission_hsu_spot_veto.csv"
D_COMPETITION = ABLATION / "competition_inference"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_pair_evidence(data, rows):
    d_submission = json.loads((ABLATION / "submission_manifest.json").read_text())
    d_match = d_submission["matching"]
    d_features, indices = archive_rows(D_ARCHIVE, data)
    if (
        d_match["status"] != "complete"
        or d_match["config"]["features"] != d_features["signature"]
    ):
        raise ValueError("Archived competition D scores do not match their features")
    folder = (
        D_COMPETITION
        / "pair_scores"
        / f"D_spots_competition-{d_match['signature'][:12]}"
    )
    if (
        json.loads((folder / "manifest.json").read_text())["signature"]
        != d_match["signature"]
    ):
        raise ValueError("Archived competition D score signature differs")
    matrix = np.load(folder / "scores.npy", mmap_mode="r")
    views = rows.orientation.to_numpy()
    original = rows.F.to_numpy()
    same_view = (views[:, None] == views[None, :]) & np.isin(views, VIEWS)[:, None]
    a, b = np.where(np.triu(same_view & (original[:, None] == original[None, :]), 1))
    left, right = rows.index.to_numpy()[a], rows.index.to_numpy()[b]
    d = matrix[indices[left], indices[right]]
    if not np.isfinite(d).all():
        raise ValueError("Missing competition D scores on reviewed pairs")
    return pd.DataFrame(
        {
            "query": left,
            "candidate": right,
            "image_a": rows.image_id.to_numpy()[a],
            "image_b": rows.image_id.to_numpy()[b],
            "view": views[a],
            "method_d": d,
        }
    )


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    DEST.mkdir(parents=True, exist_ok=True)
    calibration = json.loads((OUT / "metrics.json").read_text())
    thresholds = calibration["split_ablation"]["spot"]["thresholds_from_tuning"]
    if set(thresholds) != set(VIEWS) or not all(
        0 < x <= 1 for x in thresholds.values()
    ):
        raise ValueError("Both tuned spot thresholds are required")
    original_file = REFERENCE / "submission_hsu_combined.csv"
    original_sha = sha256(original_file)
    if original_sha != calibration["reference"]["sha256"]:
        raise ValueError(
            "HSU submission does not match the reference used in validation"
        )
    original = pd.read_csv(original_file, dtype="string")
    metadata, sample = read_metadata(DATA)
    data = pd.read_csv(ABLATION / "input_rows.csv", dtype=str).fillna("")
    rows = data[data.split.eq("test")].copy()
    expected = metadata.loc[metadata.split.eq("test") & metadata.dataset.eq(SALAMANDER)]
    if set(rows.image_id) != set(expected.image_id) or len(set(rows.image_id)) != 689:
        raise ValueError("Salamander input does not cover all 689 competition IDs")
    if not rows.image_id.is_unique or not rows.identity.eq("").all():
        raise ValueError("Unexpected IDs or identity labels in competition data")
    rows["F"] = rows.image_id.map(original.set_index("image_id").cluster)
    d_labels = pd.read_csv(
        D_COMPETITION / "salamander_predictions.csv", dtype="string"
    ).set_index("image_id")
    if not d_labels.index.is_unique or set(d_labels.index) != set(rows.image_id):
        raise ValueError("Unexpected competition D predictions")
    rows["d_cluster"] = rows.image_id.map(d_labels.cluster)
    pairs = prepare_pair_evidence(data, rows)
    add_spot_evidence(data, pairs)
    revised, splits, low = split_at_thresholds(rows, pairs, "spot", thresholds)
    replacement = rows[["image_id", "orientation", "F"]].copy()
    replacement["cluster"] = revised
    result = merge_only_salamanders(
        metadata, sample, original, replacement[["image_id", "cluster"]]
    )
    a, b = np.triu_indices(len(rows), 1)
    old, new = rows.F.to_numpy(), revised.to_numpy()
    before, after = old[a] == old[b], new[a] == new[b]
    if (after & ~before).any():
        raise AssertionError("Spot veto introduced a merge")
    removed = int((before & ~after).sum())
    if not removed:
        raise RuntimeError("The test partition is identical to the existing submission")
    replacement["changed"] = replacement.F.ne(revised)
    csv_atomic(pairs, DEST / "pair_evidence.csv")
    csv_atomic(replacement, DEST / "salamander_partitions.csv")
    csv_atomic(result, SUBMISSION)
    pd.testing.assert_frame_equal(pd.read_csv(SUBMISSION, dtype="string"), result)
    manifest = {
        "file": SUBMISSION.name,
        "sha256": sha256(SUBMISSION),
        "baseline_submission_id": 58532464,
        "baseline_sha256": original_sha,
        "model_sha256": sha256(LEARNED / "single.pt"),
        "rows": len(result),
        "salamander_rows": len(rows),
        "other_rows_preserved": len(result) - len(rows),
        "tuning_thresholds": thresholds,
        "reviewed_same_view_pairs": len(pairs),
        "eligible_low_score_pairs": len(low),
        "split_groups": splits,
        "changed_salamander_rows": int(replacement.changed.sum()),
        "salamander_groups_before": int(rows.F.nunique()),
        "salamander_groups_after": int(revised.nunique()),
        "removed_salamander_pairs": removed,
        "largest_salamander_group_before": int(rows.F.value_counts().max()),
        "largest_salamander_group_after": int(revised.value_counts().max()),
    }
    write_json(DEST / "submission_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
