"""Load existing validation roles without creating another split."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from baseline.features import read_metadata

DATASETS = ("LynxID2025", "SeaTurtleID2022")


def frozen_dataset(data_root: Path, baseline_output: Path, dataset: str):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    metadata, _ = read_metadata(data_root)
    split_path = baseline_output / "split_manifest.csv"
    splits = pd.read_csv(split_path, dtype="string").fillna("")
    if splits.image_id.duplicated().any() or set(splits.image_id) != set(metadata.image_id):
        raise ValueError("Frozen split does not match metadata image IDs")
    aligned = splits.set_index("image_id").loc[metadata.image_id]
    for column in ["identity", "path", "dataset", "split", "date", "orientation"]:
        if aligned[column].tolist() != metadata[column].tolist():
            raise ValueError(f"Frozen metadata differs in {column}")
    result = metadata.copy()
    result["role"] = aligned.role.to_numpy()
    result["global_index"] = range(len(result))
    result = result[result.dataset.eq(dataset)].reset_index(drop=True)
    if not set(result.role).issubset({"gallery", "tuning", "holdout", "competition_test"}):
        raise ValueError("Unexpected validation role")
    if not result.loc[result.split.eq("test"), "role"].eq("competition_test").all():
        raise ValueError("Competition test must stay outside validation")
    if not all(result.role.eq(role).any() for role in ["gallery", "tuning", "holdout"]):
        raise ValueError("Missing frozen gallery, tuning or holdout")
    return result, hashlib.sha256(split_path.read_bytes()).hexdigest()
