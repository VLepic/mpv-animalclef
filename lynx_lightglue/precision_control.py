"""Original LightGlue weights in FP32, to separate precision from weight updates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from baseline.features import write_json
from lynx_experiments.common import ROOT, inputs, verify_protected
from lynx_experiments.fusion import calibrated_matrices, fit_calibration, predict, tune
from lynx_experiments.local import match


def run():
    torch.set_num_threads(8)
    parent = ROOT / "outputs/lynx_lightglue_finetune"
    output = parent / "precision_control"
    output.mkdir(parents=True, exist_ok=True)
    reference_root = ROOT / "outputs/lynx_wildfusion"
    reference = json.loads((reference_root / "metrics.json").read_text())
    verify_protected(json.loads((parent / "protected_all.json").read_text()))
    if (output / "metrics.json").exists():
        return json.loads((output / "metrics.json").read_text())
    data, split, _, vectors, _ = inputs()
    if split != reference["split_sha256"]:
        raise ValueError("FP32 control split differs")
    with threadpool_limits(limits=8):
        global_scores = np.clip(vectors @ vectors.T, -1, 1)
    features = reference["features"]
    root = Path(features["root"])
    arrays = {
        name: np.load(root / f"{name}.npy", mmap_mode="r")
        for name in ["descriptors", "keypoints", "counts", "sizes"]
    }
    pairs = np.load(reference_root / "candidate_pairs.npy")
    write_json(
        parent / "status.json",
        {"stage": "precision_control_matching", "pairs": len(pairs)},
    )
    local, matching = match(data, pairs, arrays, features, output, force_fp32=True)
    models, calibration = fit_calibration(data, global_scores, local)
    scores = calibrated_matrices(data, global_scores, local, models)["wildfusion"]
    parameters, ari, trials = tune(data, scores)
    trials.to_csv(output / "tuning_trials.csv", index=False)
    measured, predictions = predict(data, scores, parameters)
    predictions.to_csv(output / "holdout.csv", index=False)
    result = {
        "status": "complete",
        "label": "Původní váhy LightGlue, FP32 kontrola",
        "parameters": vars(parameters),
        "tuning_ari": ari,
        **measured,
        "matching": matching,
        "calibration": calibration,
        "split_sha256": split,
        "weights_unchanged": True,
        "purpose": "Same original network and feature/candidate budget; FP32 instead of AMP. All calibration/parameters tuned on original tuning only.",
    }
    write_json(output / "metrics.json", result)
    verify_protected(json.loads((parent / "protected_all.json").read_text()))
    print(
        "LIGHTGLUE_FP32_CONTROL_COMPLETE",
        json.dumps(
            {
                k: result[k]
                for k in [
                    "tuning_ari",
                    "ari",
                    "known_top1_accuracy",
                    "known_knn_accuracy",
                ]
            }
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
