"""Replace only salamander test predictions, using frozen variant-D parameters."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.evaluation import make_submission
from baseline.features import read_metadata, write_json
from .data import frozen_salamanders
from .evaluation import Thresholds, cluster_labels, query_scores, unknown_tree
from .local import pairwise_scores

DATASET = "SalamanderID2025"


def competition_pairs(data):
    gallery = data.index[data.split.eq("train")].to_numpy()
    query = data.index[data.split.eq("test")].to_numpy()
    if not len(gallery) or not len(query):
        raise ValueError("Competition inference requires train references and test queries")
    cross = np.column_stack([np.repeat(query, len(gallery)), np.tile(gallery, len(query))])
    i, j = np.triu_indices(len(query), k=1)
    return np.concatenate([cross, np.column_stack([query[i], query[j]])]).astype("int32")


def predict_competition(data, scores, parameters):
    """Restore all train references; never compute metrics on missing test labels."""
    inference = data.copy()
    inference["role"] = np.where(inference.split.eq("train"), "gallery", "competition_test")
    gallery, query, _, ranking, predicted, confidence = query_scores(inference, scores, "competition_test")
    accepted = confidence >= parameters.known
    rejected, tree = unknown_tree(scores, query, accepted, parameters.scale)
    labels = cluster_labels(predicted, accepted, rejected, tree, parameters)
    output = query[["image_id", "dataset", "orientation"]].copy()
    output["cluster"] = [f"cluster_{DATASET}_{label}" for label in labels]
    output["nearest_image_id"] = gallery.image_id.to_numpy()[ranking[:, 0]]
    output["nearest_identity"] = predicted
    output["match_count"] = confidence
    output["accepted_known"] = accepted
    return output


def merge_only_salamanders(metadata, sample, baseline, replacement):
    if baseline.image_id.tolist() != sample.image_id.tolist():
        raise ValueError("Original baseline order does not match the sample")
    make_submission(metadata, sample, baseline)
    expected = set(metadata.loc[metadata.split.eq("test") & metadata.dataset.eq(DATASET), "image_id"])
    if replacement.image_id.duplicated().any() or set(replacement.image_id) != expected:
        raise ValueError("Replacement must contain exactly the salamander test IDs once each")
    result = baseline.copy()
    changed = result.image_id.isin(expected)
    lookup = replacement.set_index("image_id").cluster
    result.loc[changed, "cluster"] = result.loc[changed, "image_id"].map(lookup)
    result = make_submission(metadata, sample, result)
    if result.loc[~changed, ["image_id", "cluster"]].values.tolist() != baseline.loc[~changed, ["image_id", "cluster"]].values.tolist():
        raise AssertionError("Non-salamander predictions changed")
    return result


def run(data_root=Path("/data/animal-clef-26-zcu-fav"), baseline_output=Path("/workspace/outputs/baseline"),
        ablation_output=Path("/workspace/outputs/salamander_ablation"), destination=None, *, batch_size=32):
    import torch

    torch.set_num_threads(8)
    data_root, baseline_output, ablation_output = map(Path, [data_root, baseline_output, ablation_output])
    destination = Path(destination) if destination else ablation_output/"submission.csv"
    original_path = baseline_output/"submission.csv"
    if destination.resolve() == original_path.resolve():
        raise ValueError("New submission must not overwrite the original baseline")
    original_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
    baseline = pd.read_csv(original_path, dtype="string").fillna("")
    metadata, sample = read_metadata(data_root)
    data, split_hash = frozen_salamanders(data_root, baseline_output)
    metrics = json.loads((ablation_output/"metrics.json").read_text())
    if metrics["status"] != "complete" or metrics["split_sha256"] != split_hash:
        raise ValueError("Completed ablation with the original validation is required")
    variant = "D_spots_local"
    parameters = Thresholds(**metrics["variants"][variant]["parameters"])
    feature_manifest = metrics["model_provenance"][variant]["features"]
    if feature_manifest["config"]["image_ids"] != data.image_id.tolist():
        raise ValueError("Local feature row order differs from current metadata")
    root = Path(feature_manifest["root"])
    arrays = {name: np.load(root/f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ["descriptors", "keypoints", "counts", "sizes"]}
    pairs = competition_pairs(data)
    work = ablation_output/"competition_inference"
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"status.json", {"stage": "matching", "variant": variant, "pairs": len(pairs)})
    print("COMPETITION_INFERENCE", {"gallery": int(data.split.eq("train").sum()), "queries": int(data.split.eq("test").sum()),
                                    "pairs": len(pairs), "parameters": metrics["variants"][variant]["parameters"]}, flush=True)
    scores, match_manifest = pairwise_scores(data, pairs, arrays, feature_manifest, work, "D_spots_competition", batch_size=batch_size)
    predictions = predict_competition(data, scores, parameters)
    predictions.to_csv(work/"salamander_predictions.csv", index=False)
    result = merge_only_salamanders(metadata, sample, baseline, predictions)
    if hashlib.sha256(original_path.read_bytes()).hexdigest() != original_hash:
        raise AssertionError("Original baseline changed during generation")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+".tmp")
    result.to_csv(temporary, index=False)
    reread = pd.read_csv(temporary, dtype="string").fillna("")
    if reread.values.tolist() != result.values.tolist():
        raise AssertionError("CSV round trip changed identifiers or cluster labels")
    make_submission(metadata, sample, reread)
    os.replace(temporary, destination)
    salamander_ids = set(predictions.image_id)
    non_salamander = ~result.image_id.isin(salamander_ids)
    report = {
        "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
        "file": str(destination), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "baseline_file": str(original_path), "baseline_sha256": original_hash,
        "variant": variant, "parameters": metrics["variants"][variant]["parameters"],
        "rows": len(result), "replaced_salamander_rows": len(predictions),
        "other_rows_preserved": int(non_salamander.sum()), "original_baseline_preserved": True,
        "sample_order_preserved": result.image_id.tolist() == sample.image_id.tolist(),
        "gallery_rows": int(data.split.eq("train").sum()), "local_pair_count": len(pairs),
        "salamander_clusters": int(predictions.cluster.nunique()), "accepted_known_salamanders": int(predictions.accepted_known.sum()),
        "matching": match_manifest, "scoring": "unavailable_without_hidden_ground_truth",
        "note": "Thresholds frozen from tuning. Other datasets copied verbatim as CSV values from the original baseline. No Kaggle upload performed by this script.",
    }
    write_json(ablation_output/"submission_manifest.json", report)
    write_json(work/"status.json", {"stage": "complete", "submission": str(destination)})
    print("NEW_SUBMISSION_READY", json.dumps({k: report[k] for k in ["file", "sha256", "rows", "replaced_salamander_rows", "other_rows_preserved", "salamander_clusters"]}), flush=True)
    return report
