"""Background LightGlue adaptation, tuning selection and one frozen holdout test."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from baseline.evaluation import Parameters
from baseline.features import write_json
from lynx_experiments.common import ROOT, inputs, protected_snapshot, verify_protected
from lynx_experiments.fusion import calibrated_matrices, fit_calibration, predict, tune
from lynx_experiments.local import file_hash, match
from .core import (
    Config,
    assignment_nll,
    assignment_scores,
    feature_pair,
    model_for_training,
    parameter_digest,
    payload,
    save_checkpoint,
)
from .data import prepare_epoch


def sources(output):
    snapshot = protected_snapshot(output)
    names = [
        "outputs/lynx_wildfusion/metrics.json",
        "outputs/lynx_wildfusion/submission.csv",
        "outputs/lynx_wildfusion/submission_manifest.json",
        "outputs/lynx_wildfusion/kaggle_result.json",
        "outputs/lynx_wildfusion/candidate_pairs.npy",
        "outputs/lynx_finetune/evaluated_embeddings.npy",
        "docs/methods/15_rysi_wildfusion.md",
        "docs/methods/16_rysi_silnejsi_augmentace.md",
        "docs/methods/17_submission_wildfusion_rysi.md",
    ]
    names += [
        str(Path(torch.hub.get_dir()) / "checkpoints" / name)
        for name in ["aliked-n16.pth", "aliked_lightglue_v0-1_arxiv.pth"]
    ]
    snapshot.update({name: file_hash(ROOT / name) for name in names})
    path = output / "protected_all.json"
    if path.exists() and json.loads(path.read_text()) != snapshot:
        raise ValueError("A previously measured method changed")
    write_json(path, snapshot)
    return snapshot


def train_epoch(
    model, optimizer, arrays, epoch, output, frozen_before, config=Config()
):
    valid = np.flatnonzero(arrays["positives"] >= config.minimum_positive_matches)
    if len(valid) < max(2, config.pairs_per_epoch // 2):
        raise ValueError("Too few valid foreground homography pairs")
    model.eval()
    for i in config.train_blocks:
        model.transformers[i].train()
    model.log_assignment[-1].train()
    optimizer.zero_grad(set_to_none=True)
    losses, gradient_norms = [], []
    started = time.monotonic()
    maximum_updates = (
        math.ceil(config.pairs_per_epoch / config.accumulation) * config.epochs
    )
    epoch_updates = math.ceil(config.pairs_per_epoch / config.accumulation)
    for offset, index in enumerate(valid):
        first, second, m0, m1 = feature_pair(arrays, int(index))
        scores = assignment_scores(model, first, second)
        loss = assignment_nll(scores, m0, m1)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite LightGlue loss")
        divisor = min(
            config.accumulation,
            len(valid) - (offset // config.accumulation) * config.accumulation,
        )
        (loss / divisor).backward()
        losses.append(float(loss.detach()))
        if (offset + 1) % config.accumulation == 0 or offset + 1 == len(valid):
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.clip_norm,
                error_if_nonfinite=True,
            )
            gradient_norms.append(float(norm))
            step = (epoch - 1) * epoch_updates + offset // config.accumulation
            cosine = 0.2 + 0.8 * 0.5 * (
                1 + math.cos(math.pi * min(1.0, step / max(maximum_updates, 1)))
            )
            warmup = min(1.0, (step + 1) / 20)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * cosine * warmup
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (offset + 1) % 64 == 0 or offset + 1 == len(valid):
            write_json(
                output / "status.json",
                {
                    "stage": "training_lightglue",
                    "epoch": epoch,
                    "epochs": config.epochs,
                    "completed": offset + 1,
                    "total": len(valid),
                    "mean_loss": float(np.mean(losses)),
                },
            )
            print(
                "LG_TRAIN",
                epoch,
                offset + 1,
                len(valid),
                round(float(np.mean(losses)), 5),
                flush=True,
            )
    if parameter_digest(model, frozen_only=True) != frozen_before:
        raise AssertionError("A frozen LightGlue parameter changed")
    if not gradient_norms or max(gradient_norms) <= 0:
        raise AssertionError("Matcher received no gradients")
    return {
        "epoch": epoch,
        "train_nll": float(np.mean(losses)),
        "trained_pairs": len(valid),
        "optimizer_updates": len(gradient_norms),
        "max_gradient_norm": max(gradient_norms),
        "elapsed_training_seconds": time.monotonic() - started,
        "frozen_matcher_parameters_unchanged": True,
    }


def smoke(output):
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    data, _, weak, _, paths = inputs()
    config = replace(Config(), pairs_per_epoch=8, epochs=1)
    folder = output / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    arrays, pairs = prepare_epoch(data, paths, folder, 1, weak["signature"], config)
    model = model_for_training(config)
    frozen = parameter_digest(model, frozen_only=True)
    before = parameter_digest(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    record = train_epoch(model, optimizer, arrays, 1, folder, frozen, config)
    assert before != parameter_digest(model)
    result = {
        "status": "passed",
        "aliked_frozen_unchanged": pairs["aliked_frozen_unchanged"],
        "aliked_has_gradients": False,
        "native_assignment_nll_finite": True,
        "trainable_matcher_weights_changed": True,
        "frozen_matcher_weights_unchanged": True,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        **record,
    }
    write_json(output / "smoke_check.json", result)
    print("LIGHTGLUE_SMOKE_PASSED", json.dumps(result), flush=True)
    return result


def tuning_epoch(data, global_scores, pairs, arrays, features, checkpoint, folder):
    path = folder / "tuning_result.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["checkpoint_sha256"] != file_hash(checkpoint):
            raise ValueError("Tuning checkpoint differs")
        return result
    local, matching = match(
        data,
        pairs,
        arrays,
        features,
        folder / "tuning",
        checkpoint=checkpoint,
        force_fp32=True,
    )
    models, calibration = fit_calibration(data, global_scores, local)
    scores = calibrated_matrices(data, global_scores, local, models)["wildfusion"]
    parameters, ari, trials = tune(data, scores)
    trials.to_csv(folder / "tuning_trials.csv", index=False)
    measured, predictions = predict(data, scores, parameters, role="tuning")
    if not np.isclose(ari, measured["ari"], atol=1e-12):
        raise AssertionError("Tuning rule differs")
    predictions.to_csv(folder / "tuning_predictions.csv", index=False)
    result = {
        "parameters": vars(parameters),
        "tuning_ari": ari,
        "matching": matching,
        "calibration": calibration,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "tuning_only": True,
    }
    write_json(path, result)
    print("LIGHTGLUE_TUNING_RESULT", folder.name, ari, flush=True)
    return result


def _run(output, config):
    torch.set_num_threads(8)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    protected = sources(output)
    data, split_hash, weak, vectors, paths = inputs()
    reference_root = ROOT / "outputs/lynx_wildfusion"
    reference = json.loads((reference_root / "metrics.json").read_text())
    if reference["split_sha256"] != split_hash or reference["status"] != "complete":
        raise ValueError("Completed current WildFusion on the frozen split is required")
    configuration = {
        "config": payload(config),
        "reference_signature": reference["signature"],
        "split_sha256": split_hash,
        "protected": protected,
        "selection": "best trained checkpoint by original tuning ARI only; one final holdout",
        "pretrained_aliked_weights_sha256": reference["features"]["config"][
            "weights_sha256"
        ],
    }
    signature = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    if (output / "config.json").exists() and json.loads(
        (output / "config.json").read_text()
    ) != configuration:
        raise ValueError("Fine-tuning directory belongs to another configuration")
    write_json(output / "config.json", configuration)
    if (output / "metrics.json").exists():
        metrics = json.loads((output / "metrics.json").read_text())
        if metrics["signature"] != signature:
            raise ValueError("Completed experiment signature differs")
        from .report import finalize

        finalize(output, metrics)
        return metrics
    data.to_csv(output / "frozen_rows.csv", index=False)
    data[data.role.eq("gallery")].to_csv(output / "training_rows.csv", index=False)
    with threadpool_limits(limits=8):
        global_scores = np.clip(vectors @ vectors.T, -1, 1)
    pairs = np.load(reference_root / "candidate_pairs.npy")
    roles = data.role.to_numpy()
    istuning = (roles[pairs[:, 0]] == "tuning") | (roles[pairs[:, 1]] == "tuning")
    tuning_pairs, holdout_pairs = pairs[istuning], pairs[~istuning]
    if np.any(np.isin(roles[tuning_pairs], ["holdout", "competition_test"])) or np.any(
        np.isin(roles[holdout_pairs], ["tuning", "competition_test"])
    ):
        raise ValueError("Candidate pairs cross validation roles")
    feature_root = Path(reference["features"]["root"])
    arrays = {
        name: np.load(feature_root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ["descriptors", "keypoints", "counts", "sizes"]
    }
    features = reference["features"]
    weights = Path(torch.hub.get_dir()) / "checkpoints"
    if file_hash(weights / "aliked-n16.pth") != features["config"]["weights_sha256"]:
        raise ValueError("ALIKED weights differ from the current WildFusion reference")
    if (
        file_hash(weights / "aliked_lightglue_v0-1_arxiv.pth")
        != reference["matching"]["config"]["weights_sha256"]
    ):
        raise ValueError("Pretrained LightGlue weights differ from the reference")
    if not (output / "smoke_check.json").exists():
        smoke(output)
    model = model_for_training(config)
    frozen = parameter_digest(model, frozen_only=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history = []
    best = None
    stale = 0
    pair_records = []
    for epoch in range(1, config.epochs + 1):
        folder = output / "epochs" / f"epoch{epoch:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "model.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (
                saved["signature"] != signature
                or saved["frozen_matcher_digest"] != frozen
            ):
                raise ValueError("Saved LightGlue checkpoint provenance differs")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            training = saved["training"]
            pair_manifest = saved["training_pairs"]
        else:
            prepared, pair_manifest = prepare_epoch(
                data, paths, output, epoch, weak["signature"], config
            )
            training = train_epoch(
                model, optimizer, prepared, epoch, output, frozen, config
            )
            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                epoch=epoch,
                signature=signature,
                config=payload(config),
                frozen_matcher_digest=frozen,
                training=training,
                training_pairs=pair_manifest,
            )
            write_json(
                output / "last.json",
                {"epoch": epoch, "checkpoint": str(checkpoint), "signature": signature},
            )
        pair_records.append(pair_manifest)
        write_json(
            output / "status.json",
            {"stage": "tuning_matching", "epoch": epoch, "pairs": len(tuning_pairs)},
        )
        evaluated = tuning_epoch(
            data, global_scores, tuning_pairs, arrays, features, checkpoint, folder
        )
        row = {
            **training,
            "tuning_ari": evaluated["tuning_ari"],
            **evaluated["parameters"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if (
            best is None
            or evaluated["tuning_ari"] > best["tuning_ari"] + config.min_delta
        ):
            best = {**evaluated, "epoch": epoch}
            stale = 0
        else:
            stale += 1
        write_json(
            output / "best_selection.json",
            {**best, "selected_using_holdout": False, "stale_epochs": stale},
        )
        if stale >= config.patience:
            break
    verify_protected(protected)
    if parameter_digest(model, frozen_only=True) != frozen:
        raise AssertionError("Frozen matcher prefix changed")
    del model, optimizer
    torch.cuda.empty_cache()
    best_checkpoint = Path(best["checkpoint"])
    shutil.copyfile(best_checkpoint, output / "best.pt")
    write_json(
        output / "status.json",
        {
            "stage": "holdout_matching",
            "best_epoch": best["epoch"],
            "pairs": len(holdout_pairs),
        },
    )
    held, held_matching = match(
        data,
        holdout_pairs,
        arrays,
        features,
        output / "holdout",
        checkpoint=best_checkpoint,
        force_fp32=True,
    )
    tuned = np.load(Path(best["matching"]["root"]) / "scores.npy", mmap_mode="r")
    combined = np.maximum(held, tuned)
    models, calibration = fit_calibration(data, global_scores, combined)
    if calibration != best["calibration"]:
        raise AssertionError("Calibration changed after checkpoint selection")
    scores = calibrated_matrices(data, global_scores, combined, models)["wildfusion"]
    np.save(output / "wildfusion_scores.npy", scores, allow_pickle=False)
    measured, predictions = predict(data, scores, Parameters(**best["parameters"]))
    predictions.to_csv(output / "finetuned_holdout.csv", index=False)
    shutil.copyfile(
        reference_root / "wildfusion_holdout.csv", output / "current_holdout.csv"
    )
    variants = {
        "current": {
            **reference["variants"]["wildfusion"],
            "label": "Současný WildFusion",
        },
        "finetuned": {
            "label": "WildFusion + dotrénovaný LightGlue",
            "tuning_ari": best["tuning_ari"],
            "parameters": best["parameters"],
            **measured,
        },
    }
    comparison = [
        {
            "variant": key,
            "label": v["label"],
            "holdout_ari": v["ari"],
            "tuning_ari": v["tuning_ari"],
            "known_top1_accuracy": v["known_top1_accuracy"],
            "known_knn_accuracy": v["known_knn_accuracy"],
            "known_recall_at5_images": v["known_recall_at5_images"],
            **v["parameters"],
        }
        for key, v in variants.items()
    ]
    pd.DataFrame(comparison).to_csv(output / "comparison.csv", index=False)
    metrics = {
        "status": "complete",
        "signature": signature,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config": payload(config),
        "split_sha256": split_hash,
        "split_counts": data.role.value_counts().to_dict(),
        "variants": variants,
        "selected_by_tuning": max(variants, key=lambda x: variants[x]["tuning_ari"]),
        "best_epoch": best["epoch"],
        "completed_epochs": len(history),
        "checkpoint": str(output / "best.pt"),
        "checkpoint_sha256": file_hash(output / "best.pt"),
        "source_checkpoint": str(best_checkpoint),
        "calibration": calibration,
        "training_pair_manifests": pair_records,
        "frozen_matcher_digest": frozen,
        "frozen_matcher_parameters_unchanged": True,
        "aliked_frozen_unchanged": all(
            m["aliked_frozen_unchanged"] for m in pair_records
        ),
        "aliked_weights_sha256": features["config"]["weights_sha256"],
        "tuning_pairs": len(tuning_pairs),
        "holdout_pairs": len(holdout_pairs),
        "tuning_matching": best["matching"],
        "holdout_matching": held_matching,
        "protected_artifacts": protected,
        "holdout_used_for_checkpoint_or_calibration": False,
        "competition_test_used": False,
        "kaggle_score_for_this_candidate": None,
        "current_reference_kaggle_score_user_reported": 0.36236,
        "caveat": "Exploratory reuse of the same holdout. Synthetic homographies do not reproduce all real animal deformations.",
    }
    write_json(output / "metrics.json", metrics)
    from .report import finalize

    finalize(output, metrics)
    return metrics


def run(config=Config(), *, smoke_only=False):
    import fcntl

    output = ROOT / "outputs/lynx_lightglue_finetune"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "A LightGlue fine-tuning process is already running"
            ) from exc
        try:
            return smoke(output) if smoke_only else _run(output, config)
        except Exception as exc:
            write_json(output / "status.json", {"stage": "failed", "error": str(exc)})
            raise
