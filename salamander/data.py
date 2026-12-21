"""Reuse the exact rows and roles of the previously evaluated baseline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from baseline.features import read_metadata


def frozen_salamanders(data_root: Path, baseline_output: Path):
    metadata, _ = read_metadata(data_root)
    split_path = baseline_output / "split_manifest.csv"
    splits = pd.read_csv(split_path, dtype="string").fillna("")
    if splits.image_id.duplicated().any() or set(splits.image_id) != set(metadata.image_id):
        raise ValueError("Frozen validation no longer matches metadata image IDs")
    aligned = splits.set_index("image_id").loc[metadata.image_id]
    for column in ["identity", "path", "dataset", "split", "date", "orientation"]:
        if aligned[column].tolist() != metadata[column].tolist():
            raise ValueError(f"Frozen validation metadata differs in {column}")
    roles = aligned.role.to_numpy()
    allowed = {"gallery", "tuning", "holdout", "competition_test"}
    if not set(roles).issubset(allowed):
        raise ValueError("Unknown frozen role")
    result = metadata.copy()
    result["role"] = roles
    result["global_index"] = range(len(result))
    result = result[result.dataset.eq("SalamanderID2025")].reset_index(drop=True)
    if not len(result) or result.loc[result.split.eq("test"), "role"].ne("competition_test").any():
        raise ValueError("Invalid salamander test roles")
    signature = hashlib.sha256(split_path.read_bytes()).hexdigest()
    return result, signature


def required_pairs(data):
    """Every query-gallery and within-query pair; never shortlist by MegaDescriptor."""
    import numpy as np

    gallery = data.index[data.role.eq("gallery")].to_numpy()
    parts = []
    for role in ["tuning", "holdout"]:
        query = data.index[data.role.eq(role)].to_numpy()
        if not len(query) or not len(gallery):
            raise ValueError("Frozen validation requires gallery, tuning and holdout")
        parts.append(np.column_stack([np.repeat(query, len(gallery)), np.tile(gallery, len(query))]))
        i, j = np.triu_indices(len(query), k=1)
        parts.append(np.column_stack([query[i], query[j]]))
    return np.concatenate(parts).astype("int32")
