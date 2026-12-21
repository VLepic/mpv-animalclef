"""Frozen inputs and protection of previously measured methods."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from animal_ablation.data import frozen_dataset
from baseline.features import write_json

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/data/animal-clef-26-zcu-fav")


def inputs():
    data, split_hash = frozen_dataset(
        DATA_ROOT, ROOT / "outputs/baseline", "LynxID2025"
    )
    weak = json.loads((ROOT / "outputs/lynx_finetune/metrics.json").read_text())
    if weak["split_sha256"] != split_hash or weak["training_images"] != 1256:
        raise ValueError(
            "The validated mild-policy model does not match frozen validation"
        )
    # Use gallery-only validation embeddings, never the 77-identity final refit.
    vectors = np.load(
        ROOT / "outputs/lynx_finetune/evaluated_embeddings.npy", allow_pickle=False
    )
    valid = data.role.ne("competition_test").to_numpy()
    if vectors.shape != (len(data), 1536) or not np.isfinite(vectors[valid]).all():
        raise ValueError("Missing validated MegaDescriptor embeddings")
    paths_by_id = json.loads(
        (ROOT / "outputs/lynx_finetune/crop_paths.json").read_text()
    )
    paths = [Path(paths_by_id[str(image_id)]) for image_id in data.image_id]
    return data, split_hash, weak, vectors, paths


def protected_snapshot(output):
    names = [
        "docs/methods/14_rysi_finetune_megadescriptor.md",
        "outputs/baseline/submission.csv",
        "outputs/baseline/split_manifest.csv",
        "outputs/salamander_ablation/submission.csv",
        "outputs/salamander_ablation/metrics.json",
        "outputs/animal_sam_ablation/SeaTurtleID2022/metrics.json",
        "outputs/lynx_finetune/metrics.json",
        "outputs/lynx_finetune/best.pt",
        "outputs/lynx_finetune/final_all_train/model.pt",
    ]
    path = Path(output) / "protected.json"
    current = {}
    for name in names:
        with (ROOT / name).open("rb") as handle:
            current[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError("A protected previous method changed")
    else:
        write_json(path, current)
    return current


def verify_protected(snapshot):
    for name, expected in snapshot.items():
        with (ROOT / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise AssertionError(f"Protected artifact changed: {name}")
