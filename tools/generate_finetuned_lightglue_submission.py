"""Apply the validation-selected lynx matcher to the archived competition candidates."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.evaluation import Parameters
from baseline.features import read_metadata, write_json
from lynx_experiments.common import DATA_ROOT, inputs
from lynx_experiments.local import file_hash, match
from lynx_experiments.submission import (
    competition_pairs,
    frozen_calibrators,
    fused_competition_scores,
    merge_only_lynxes,
    predict_competition,
)


def read_json(path):
    return json.loads(path.read_text())


def main():
    torch.set_num_threads(8)
    previous = ROOT / "outputs/lynx_wildfusion"
    source = previous / "competition_inference"
    trained = ROOT / "outputs/lynx_lightglue_finetune"
    output = trained / "competition_inference"
    output.mkdir(parents=True, exist_ok=True)
    last = read_json(previous / "submission_manifest.json")
    metrics = read_json(trained / "metrics.json")
    selected = read_json(trained / "best_selection.json")
    data, split_hash, _, validated_vectors, _ = inputs()
    checkpoint = trained / "best.pt"
    if (
        last["sha256"] != file_hash(previous / "submission.csv")
        or metrics["selected_by_tuning"] != "finetuned"
        or split_hash != metrics["split_sha256"]
        or not selected["tuning_only"]
        or selected["selected_using_holdout"]
        or selected["epoch"] != metrics["best_epoch"]
        or selected["checkpoint_sha256"] != file_hash(checkpoint)
        or selected["calibration"] != metrics["calibration"]
    ):
        raise ValueError("The selected validation run or source submission differs")
    models = frozen_calibrators(data, validated_vectors, selected)
    embed = read_json(source / "global_embeddings.json")
    features = last["features"]
    if (
        embed["config"]["image_ids"] != data.image_id.tolist()
        or features["config"]["image_ids"] != data.image_id.tolist()
        or not features["config"]["test_images_extracted"]
        or embed["config"]["checkpoint_sha256"]
        != last["final_encoder"]["checkpoint_sha256"]
        or embed["sha256"] != file_hash(source / "global_embeddings.npy")
    ):
        raise ValueError("The competition feature caches differ")
    vectors = np.load(source / "global_embeddings.npy")
    with threadpool_limits(limits=8):
        global_scores = np.clip(vectors @ vectors.T, -1, 1)
    pairs = competition_pairs(data, global_scores)
    pairs_hash = hashlib.sha256(pairs.tobytes()).hexdigest()
    if pairs_hash != last["matching"]["config"]["pairs_sha256"]:
        raise ValueError("Competition pair list differs from the archived list")
    arrays = {
        name: np.load(Path(features["root"]) / f"{name}.npy", mmap_mode="r")
        for name in ("descriptors", "keypoints", "counts", "sizes")
    }
    local, matching = match(
        data, pairs, arrays, features, output, checkpoint=checkpoint, force_fp32=True
    )
    scores = fused_competition_scores(data, global_scores, local, models)
    parameters = Parameters(**selected["parameters"])
    lynxes = predict_competition(data, scores, parameters)
    metadata, sample = read_metadata(DATA_ROOT)
    original = pd.read_csv(previous / "submission.csv", dtype="string")
    result = merge_only_lynxes(metadata, sample, original, lynxes)
    path = output / "submission.csv"
    temporary = path.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    restored = pd.read_csv(temporary, dtype="string")
    if not restored.equals(result.astype("string")):
        raise ValueError("Serialized CSV differs from predictions")
    if path.exists() and file_hash(temporary) != file_hash(path):
        raise ValueError("An earlier export at this path has different predictions")
    os.replace(temporary, path)
    lynxes.to_csv(output / "lynx_predictions.csv", index=False)
    report = {
        "sha256": file_hash(path),
        "previous_csv_sha256": last["sha256"],
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "epoch": selected["epoch"],
        "parameters": vars(parameters),
        "split_sha256": split_hash,
        "competition_embeddings_sha256": embed["sha256"],
        "feature_signature": features["signature"],
        "matching_signature": matching["signature"],
        "precision": matching["config"]["precision"],
        "pairs": len(pairs),
        "pairs_sha256": pairs_hash,
        "rows": len(result),
        "lynxes": len(lynxes),
        "lynx_clusters": lynxes.cluster.nunique(),
        "accepted_known": int(lynxes.accepted_known.sum()),
        "changed_labels": int((original.cluster != restored.cluster).sum()),
        "other_species_preserved": len(result) - len(lynxes),
    }
    write_json(output / "submission_manifest.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
