"""MegaDescriptor + ALIKED/LightGlue on the original lynx validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from baseline.evaluation import Parameters, predict_queries
from baseline.features import write_json
from .common import ROOT, inputs, protected_snapshot, verify_protected
from .fusion import calibrated_matrices, candidate_pairs, fit_calibration, predict, tune
from .local import extract, match


def coverage(data, pairs):
    selected = {tuple(pair) for pair in pairs.tolist()}
    labels = data.identity.to_numpy(dtype=str)
    gallery = data.index[data.role.eq("gallery")].to_numpy()
    result = {}
    for role in ["tuning", "holdout"]:
        query = data.index[data.role.eq(role)].to_numpy()
        known = [i for i in query if labels[i] in set(labels[gallery])]
        recalled = sum(
            any(
                tuple(sorted((int(i), int(j)))) in selected
                for j in gallery
                if labels[j] == labels[i]
            )
            for i in known
        )
        positive, positive_selected = 0, 0
        for offset, i in enumerate(query):
            same = query[offset + 1 :][labels[query[offset + 1 :]] == labels[i]]
            positive += len(same)
            positive_selected += sum(
                tuple(sorted((int(i), int(j)))) in selected for j in same
            )
        result[role] = {
            "known_queries": len(known),
            "known_true_identity_in_shortlist": int(recalled),
            "known_identity_shortlist_recall": recalled / max(len(known), 1),
            "positive_query_query_pairs": positive,
            "positive_query_query_pairs_selected": positive_selected,
            "positive_query_pair_recall": positive_selected / max(positive, 1),
        }
    return result


def run():
    import torch

    torch.set_num_threads(8)
    output = ROOT / "outputs/lynx_wildfusion"
    output.mkdir(parents=True, exist_ok=True)
    protected = protected_snapshot(output)
    data, split_hash, weak, vectors, paths = inputs()
    config = {
        "candidate_budget": 100,
        "keypoints": 512,
        "resize_long_edge": 512,
        "confidence": 0.65,
        "global_encoder": "gallery-only mild-policy fine-tuned MegaDescriptor",
        "checkpoint_sha256": weak["checkpoint_sha256"],
        "calibration": "official isotonic, interpolation=False; tuning q-gallery and tuning q-q only",
        "fusion": "official WildFusion equal mean",
        "nonshortlisted_local_score": 0,
        "clustering": "average-link on the complete calibrated matrix",
        "version": "lynx-wildfusion-v3-native-calibration",
        "calibrated_score_dtype": "float64",
        "calibrated_score_bounds": "native strict calibration; no post-fusion clipping",
    }
    signature = hashlib.sha256(
        json.dumps(
            {"config": config, "split_sha256": split_hash}, sort_keys=True
        ).encode()
    ).hexdigest()
    if (output / "metrics.json").exists():
        metrics = json.loads((output / "metrics.json").read_text())
        if metrics["signature"] == signature:
            from .report import finalize

            finalize("wildfusion", output, metrics)
            return metrics
        legacy = dict(metrics["config"])
        old_version = legacy.get("version")
        if old_version not in {"lynx-wildfusion-v1", "lynx-wildfusion-v2-float64"}:
            raise ValueError("WildFusion output configuration differs")
        legacy.update(
            version=config["version"],
            calibrated_score_dtype="float64",
            calibrated_score_bounds=config["calibrated_score_bounds"],
        )
        if legacy != config or metrics["split_sha256"] != split_hash:
            raise ValueError("WildFusion output configuration differs")
        archive = (
            "float32_intermediate_metrics.json"
            if old_version == "lynx-wildfusion-v1"
            else "float64_clipped_intermediate_metrics.json"
        )
        write_json(output / archive, metrics)
        print("RECALIBRATING_CACHED_MATCHES_FLOAT64", flush=True)
    write_json(
        output / "config.json",
        {**config, "signature": signature, "split_sha256": split_hash},
    )
    data.to_csv(output / "frozen_rows.csv", index=False)
    write_json(
        output / "crop_paths.json",
        dict(zip(data.image_id.astype(str), map(str, paths))),
    )
    with threadpool_limits(limits=8):
        global_scores = np.clip(vectors @ vectors.T, -1, 1)
    pairs = candidate_pairs(data, global_scores, 100)
    np.save(output / "candidate_pairs.npy", pairs, allow_pickle=False)
    write_json(
        output / "status.json", {"stage": "extracting_aliked", "pairs": len(pairs)}
    )
    arrays, feature_manifest = extract(data, paths, output, weak["signature"])
    local_scores, matching_manifest = match(
        data, pairs, arrays, feature_manifest, output
    )
    write_json(output / "status.json", {"stage": "calibrating_tuning"})
    models, calibration = fit_calibration(data, global_scores, local_scores)
    write_json(output / "calibration.json", calibration)
    matrices = calibrated_matrices(data, global_scores, local_scores, models)
    results = {
        "current_md": {
            **weak["variants"]["finetuned"],
            "label": "MD s mírnými augmentacemi",
        }
    }
    summaries = []
    for name, scores in matrices.items():
        write_json(
            output / "status.json", {"stage": "tuning_parameters", "variant": name}
        )
        parameters, tuning_ari, trials = tune(data, scores)
        trials.to_csv(output / f"{name}_tuning_trials.csv", index=False)
        # Holdout is evaluated after calibration and all parameters are fixed.
        measured, predictions = predict(data, scores, parameters)
        predictions.to_csv(output / f"{name}_holdout.csv", index=False)
        np.save(output / f"{name}_scores.npy", scores, allow_pickle=False)
        results[name] = {
            "label": "Kalibrovaný MD"
            if name == "calibrated_md"
            else "WildFusion MD + ALIKED/LightGlue",
            "parameters": asdict(parameters),
            "tuning_ari": tuning_ari,
            **measured,
        }
        print("WILDFUSION_RESULT", name, json.dumps(results[name]), flush=True)
    gallery, query = data[data.role.eq("gallery")], data[data.role.eq("holdout")]
    params = Parameters(**weak["variants"]["finetuned"]["parameters"])
    _, control = predict_queries(
        gallery, query, vectors, {"LynxID2025": params}, params
    )
    if not np.isclose(
        control["LynxID2025"]["ari"], results["current_md"]["ari"], atol=1e-12
    ):
        raise AssertionError("Current MD control changed")
    for name, value in results.items():
        summaries.append(
            {
                "variant": name,
                "label": value["label"],
                "holdout_ari": value["ari"],
                "known_top1_accuracy": value["known_top1_accuracy"],
                "known_knn_accuracy": value["known_knn_accuracy"],
                "known_recall_at5_images": value["known_recall_at5_images"],
                "tuning_ari": value["tuning_ari"],
                **value["parameters"],
            }
        )
    pd.DataFrame(summaries).to_csv(output / "comparison.csv", index=False)
    verify_protected(protected)
    metrics = {
        "status": "complete",
        "experiment": "wildfusion",
        "signature": signature,
        "config": config,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "split_sha256": split_hash,
        "split_counts": data.role.value_counts().astype(int).to_dict(),
        "variants": results,
        "selected_by_tuning": max(
            results, key=lambda name: results[name]["tuning_ari"]
        ),
        "features": feature_manifest,
        "matching": matching_manifest,
        "calibration": calibration,
        "candidate_coverage": coverage(data, pairs),
        "pairs": len(pairs),
        "protected_artifacts": protected,
        "holdout_used_for_calibration_or_parameters": False,
        "competition_test_used": False,
        "caveat": "Exploratory reuse of the same holdout. Budgeted local matches; absent local scores are explicitly zero, not exhaustive matching.",
    }
    write_json(output / "metrics.json", metrics)
    from .report import finalize

    finalize("wildfusion", output, metrics)
    return metrics
