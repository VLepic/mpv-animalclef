"""Adapt on gallery only, select on tuning, evaluate the frozen holdout once."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from torch.utils.data import DataLoader

from animal_ablation.data import frozen_dataset
from animal_ablation.pipeline import verify_masks
from baseline.evaluation import Parameters, predict_queries, truth_keys, tune_parameters
from baseline.features import write_json
from .core import (AlreadyRunningError, BalancedBatches, Config, Images, configure_trainable, extract,
    configuration_payload, frozen_digest, learning_rate_factor, load_trainable, save_checkpoint, training_mode)

DATASET = "LynxID2025"


def tune(data, features, output, epoch):
    selected, fallback, trials = tune_parameters(data, features)
    parameters = selected[DATASET]
    gallery = data[data.role.eq("gallery")]
    queries = data[data.role.eq("tuning")]
    predictions, measured = predict_queries(gallery, queries, features, selected, fallback)
    score = float(adjusted_rand_score(truth_keys(queries), predictions.cluster))
    if not np.isclose(score, trials.tuning_ari.max(), atol=1e-12):
        raise AssertionError("Tuning score does not reproduce the selected grid result")
    trials.to_csv(output / f"epoch_{epoch:02d}_tuning_trials.csv", index=False)
    return score, parameters, measured[DATASET]


def _run(data_root, baseline_output, animal_output, output, config):
    import timm
    from wildlife_tools.train import ArcFaceLoss

    torch.set_num_threads(8)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    data, split_hash = frozen_dataset(data_root, baseline_output, DATASET)
    previous = json.loads((animal_output / DATASET / "metrics.json").read_text())
    if previous["split_sha256"] != split_hash:
        raise ValueError("SAM control and frozen split differ")
    records_hash = hashlib.sha256((Path(previous["segmentation"]["root"]) / "records.json").read_bytes()).hexdigest()
    if records_hash != previous["mask_records_sha256"]:
        raise ValueError("SAM source records changed; refresh the control first")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "status.json", {"stage": "verifying_inputs", "split_sha256": split_hash})
    records, _ = verify_masks(data, data_root, output, previous["segmentation"])
    root = Path(previous["segmentation"]["root"])
    paths = [(root / path).resolve() for path in records.rgb_path]
    if not all(path.is_relative_to(root.resolve()) for path in paths):
        raise ValueError("SAM crop escapes its cache root")
    write_json(output / "crop_paths.json", dict(zip(data.image_id.astype(str), map(str, paths))))
    write_json(output / "input_provenance.json", {"data_root": str(data_root), "sam_root": str(root),
        "split_sha256": split_hash, "records_sha256": records_hash})
    gallery = data[data.role.eq("gallery")]
    tuning_rows = data.index[data.role.isin(["gallery", "tuning"])].to_numpy()
    holdout_rows = data.index[data.role.eq("holdout")].to_numpy()
    classes = {str(identity): index for index, identity in enumerate(sorted(gallery.identity.astype(str).unique()))}
    gallery.to_csv(output / "training_rows.csv", index=False)
    data.to_csv(output / "frozen_rows.csv", index=False)
    signature_payload = {"config": configuration_payload(config), "split_sha256": split_hash,
        "records_sha256": records_hash, "training_ids": gallery.image_id.tolist()}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    if (output / "config.json").exists():
        old_signature = json.loads((output / "config.json").read_text())["signature"]
        if old_signature != signature:
            raise ValueError("Output belongs to another configuration; use a new output directory")
    write_json(output / "config.json", {**signature_payload, "signature": signature,
        "training_images": len(gallery), "training_identities": len(classes),
        "selection": "best trained epoch by tuning ARI only; holdout is evaluated after selection"})
    workspace = Path(__file__).resolve().parents[1]
    protected = [baseline_output / "split_manifest.csv", baseline_output / "submission.csv",
        workspace / "outputs/salamander_ablation/submission.csv",
        workspace / "outputs/salamander_ablation/metrics.json",
        animal_output / "SeaTurtleID2022/metrics.json"]
    protected_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    control_features = np.load(Path(previous["masked_cache_dir"]) / "embeddings.npy", allow_pickle=False)
    if control_features.shape != (len(data), 1536):
        raise ValueError("Control feature alignment differs")
    control_score, control_parameters, control_tuning_metrics = tune(data, control_features, output, 0)
    if asdict(control_parameters) != previous["variants"]["sam_tuned_parameters"]["parameters"]:
        raise AssertionError("Pretrained tuning control no longer reproduces the SAM experiment")
    control_predictions, control_holdout = predict_queries(gallery, data[data.role.eq("holdout")],
        control_features, {DATASET: control_parameters}, control_parameters)
    if not np.isclose(control_holdout[DATASET]["ari"], previous["variants"]["sam_tuned_parameters"]["ari"], atol=1e-12):
        raise AssertionError("Control holdout no longer reproduces the previous result")
    control_predictions.to_csv(output / "pretrained_holdout.csv", index=False)
    write_json(output / "control.json", {"tuning_ari": control_score,
        "parameters": asdict(control_parameters), "tuning_metrics": control_tuning_metrics, "holdout": control_holdout[DATASET]})
    if (output / "metrics.json").exists():
        existing = json.loads((output / "metrics.json").read_text())
        if existing["signature"] != signature:
            raise ValueError("Completed output belongs to another configuration; use a new output directory")
        return existing

    write_json(output / "status.json", {"stage": "loading_model", "training_images": len(gallery), "training_identities": len(classes)})
    model = timm.create_model(f"hf-hub:{config.model_id}@{config.revision}", pretrained=True, num_classes=0).cuda()
    trainable_names = configure_trainable(model)
    frozen_before = frozen_digest(model)
    objective = ArcFaceLoss(num_classes=len(classes), embedding_size=1536,
        margin=config.arcface_margin, scale=config.arcface_scale).cuda()
    # Initialize class proxies only from the labelled training gallery.
    with torch.no_grad():
        centers = np.stack([control_features[gallery.index[gallery.identity.eq(identity)]].mean(axis=0) for identity in classes])
        centers = torch.nn.functional.normalize(torch.from_numpy(centers).cuda(), dim=1)
        if objective.loss.W.shape != centers.T.shape:
            raise ValueError("Unexpected pinned ArcFace proxy layout")
        objective.loss.W.copy_(centers.T)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": config.backbone_lr, "base_lr": config.backbone_lr},
        {"params": objective.parameters(), "lr": config.objective_lr, "base_lr": config.objective_lr, "weight_decay": .0001},
    ], weight_decay=config.weight_decay)
    training = Images(data, paths, gallery.index.to_numpy(), training=True, classes=classes,
        augmentation_policy=config.augmentation_policy)
    history, start_epoch, best_score, best_epoch, stale, global_step = [], 1, -1., 0, 0, 0
    if (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if saved["signature"] != signature or saved["frozen_digest"] != frozen_before:
            raise ValueError("Resume checkpoint provenance differs")
        load_trainable(model, saved)
        objective.load_state_dict(saved["objective"])
        optimizer.load_state_dict(saved["optimizer"])
        history, start_epoch = saved["history"], saved["epoch"] + 1
        best_score, best_epoch, stale, global_step = saved["best_score"], saved["best_epoch"], saved["stale"], saved["global_step"]
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state_all(saved["rng_cuda"])
        print("RESUMED_EPOCH", start_epoch, flush=True)
        del saved
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    provenance = {"model_id": config.model_id, "revision": config.revision, "trainable_names": trainable_names,
        "backbone_parameters": sum(p.numel() for p in model.parameters()), "trainable_backbone_parameters": trainable_count,
        "frozen_digest": frozen_before, "precision": "BF16 autocast; FP32 weights and ArcFace loss",
        "torch": str(torch.__version__), "timm": timm.__version__, "device": torch.cuda.get_device_name(),
        "augmentation_policy": config.augmentation_policy,
        "augmentation": ("resize 384; affine ±5deg/2%/.95–1.05; brightness/contrast .15, saturation .1, grayscale .1; no flip"
            if config.augmentation_policy == "mild" else
            "resize 384; affine ±10deg/4%/.9–1.1; brightness/contrast .25, saturation .15, grayscale .2; blur .2; JPEG .25 quality55–95; erase .2 area1–8%; no flip")}
    write_json(output / "model_provenance.json", provenance)
    batches_per_epoch = math.ceil(len(training) / config.batch_size)
    total_updates = config.epochs * math.ceil(batches_per_epoch / config.accumulation)
    trained_parameter = next(p for p in model.parameters() if p.requires_grad)
    initial_parameter = trained_parameter.detach().cpu().clone()
    started = time.monotonic()
    for epoch in range(start_epoch, config.epochs+1):
        if stale >= config.patience:
            break
        sampler = BalancedBatches(training.labels, config.batch_size, config.images_per_identity, config.seed, epoch)
        loader = DataLoader(training, batch_sampler=sampler, num_workers=config.workers, pin_memory=True,
            generator=torch.Generator().manual_seed(config.seed + epoch))
        training_mode(model)
        objective.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_started, losses, correct, total = time.monotonic(), [], 0, 0
        for batch_index, (images, labels) in enumerate(loader):
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embeddings = model(images)
            loss = objective(embeddings.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite ArcFace training loss")
            group_start = (batch_index // config.accumulation) * config.accumulation
            divisor = min(config.accumulation, len(sampler)-group_start)
            (loss/divisor).backward()
            losses.append(float(loss.detach()))
            with torch.no_grad():
                prediction = (torch.nn.functional.normalize(embeddings.float(), dim=1)
                    @ torch.nn.functional.normalize(objective.loss.W, dim=0)).argmax(dim=1)
                correct += int((prediction == labels).sum())
                total += len(labels)
            if (batch_index+1) % config.accumulation == 0 or batch_index+1 == len(sampler):
                gradients = [p for group in optimizer.param_groups for p in group["params"]]
                gradient_norm = torch.nn.utils.clip_grad_norm_(gradients, config.clip_norm, error_if_nonfinite=True)
                factor = learning_rate_factor(global_step, total_updates, config.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if not (output / "smoke_check.json").exists():
                    delta = float((trained_parameter.detach().cpu()-initial_parameter).abs().max())
                    if delta <= 0 or float(gradient_norm) <= 0:
                        raise AssertionError("Trainable backbone did not receive a real update")
                    if frozen_digest(model) != frozen_before:
                        raise AssertionError("Frozen parameters changed")
                    write_json(output / "smoke_check.json", {"status": "passed", "trainable_parameter_max_delta": delta,
                        "gradient_norm_before_clipping": float(gradient_norm), "frozen_parameters_unchanged": True,
                        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated()/2**30})
            if (batch_index+1) % 32 == 0 or batch_index+1 == len(sampler):
                write_json(output / "status.json", {"stage": "training", "epoch": epoch, "maximum_epochs": config.epochs,
                    "batch": batch_index+1, "batches": len(sampler), "mean_loss": float(np.mean(losses)),
                    "elapsed_seconds": time.monotonic()-started})
                print("TRAIN_PROGRESS", epoch, batch_index+1, len(sampler), float(np.mean(losses)), flush=True)
        del loader
        write_json(output / "status.json", {"stage": "tuning_validation", "epoch": epoch})
        vectors = extract(model, data, paths, tuning_rows, workers=config.workers)
        score, parameters, tuning_metrics = tune(data, vectors, output, epoch)
        improved = score > best_score + config.min_delta
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(output / f"epoch_{epoch:02d}.pt", model, metadata={"signature": signature, "config": asdict(config),
                "epoch": epoch, "tuning_ari": score, "parameters": asdict(parameters), "classes": classes,
                "frozen_digest": frozen_before, "selection": "tuning only"})
            np.save(output / f"epoch_{epoch:02d}_validation_embeddings.npy", vectors, allow_pickle=False)
        else:
            stale += 1
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_proxy_accuracy": correct/max(total, 1),
            "tuning_ari": score, "tuning_known_top1": tuning_metrics["known_top1_accuracy"],
            "best_epoch": best_epoch, "best_tuning_ari": best_score, "improved": improved,
            "elapsed_epoch_seconds": time.monotonic()-epoch_started, **asdict(parameters)}
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        save_checkpoint(output / "last.pt", model, objective=objective, optimizer=optimizer,
            metadata={"signature": signature, "config": asdict(config), "epoch": epoch, "history": history,
                "best_score": best_score, "best_epoch": best_epoch, "stale": stale,
                "global_step": global_step, "frozen_digest": frozen_before})
        print("EPOCH_RESULT", json.dumps(row), flush=True)
    if frozen_digest(model) != frozen_before:
        raise AssertionError("Frozen weights changed during training")
    best_source = output / f"epoch_{best_epoch:02d}.pt"
    best = torch.load(best_source, map_location="cpu", weights_only=True)
    shutil.copyfile(best_source, output / "best.pt.tmp")
    os.replace(output / "best.pt.tmp", output / "best.pt")
    load_trainable(model, best)
    parameters = Parameters(**best["parameters"])
    write_json(output / "status.json", {"stage": "final_holdout", "best_epoch": best["epoch"]})
    # This is the first embedding extraction of holdout images during training.
    holdout_vectors = extract(model, data, paths, holdout_rows, workers=config.workers)
    vectors = np.load(output / f"epoch_{best_epoch:02d}_validation_embeddings.npy", allow_pickle=False)
    vectors[holdout_rows] = holdout_vectors[holdout_rows]
    fine_predictions, measured = predict_queries(gallery, data[data.role.eq("holdout")], vectors,
        {DATASET: parameters}, parameters)
    fine_predictions.to_csv(output / "finetuned_holdout.csv", index=False)
    np.save(output / "evaluated_embeddings.npy", vectors, allow_pickle=False)
    if hashlib.sha256((baseline_output / "split_manifest.csv").read_bytes()).hexdigest() != split_hash:
        raise AssertionError("Frozen split changed")
    for path, expected in protected_hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Protected artifact changed: {path}")
    with (output / "best.pt").open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    selected = "finetuned" if best["tuning_ari"] > control_score + config.min_delta else "pretrained"
    results = {
        "pretrained": {"label": "SAM + původní MegaDescriptor", "parameters": asdict(control_parameters),
            "tuning_ari": control_score, **control_holdout[DATASET]},
        "finetuned": {"label": "SAM + fine-tuned MegaDescriptor", "parameters": asdict(parameters),
            "tuning_ari": best["tuning_ari"], **measured[DATASET]},
    }
    metrics = {"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "signature": signature, "config": asdict(config), "split_sha256": split_hash,
        "training_images": len(gallery), "training_identities": len(classes),
        "split_counts": data.role.value_counts().astype(int).to_dict(), "best_epoch": best["epoch"],
        "completed_epochs": len(history), "variants": results, "selected_by_tuning": selected,
        "checkpoint": str(output / "best.pt"), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_format": "Pinned pretrained backbone plus the saved trainable parameter subset; ArcFace is not used at inference.",
        "model_provenance": provenance, "protected_artifacts_sha256": protected_hashes,
        "frozen_parameters_unchanged": True, "holdout_used_for_epoch_selection": False,
        "competition_test_used_for_training_or_selection": False,
        "caveat": "Exploratory reuse of the existing holdout; no new Kaggle score is measured. Single training seed."}
    write_json(output / "metrics.json", metrics)
    comparison = pd.DataFrame([{"variant": name, "label": value["label"], "holdout_ari": value["ari"],
        "known_top1_accuracy": value["known_top1_accuracy"], "known_knn_accuracy": value["known_knn_accuracy"],
        "known_recall_at5_images": value["known_recall_at5_images"], "tuning_ari": value["tuning_ari"],
        **value["parameters"]} for name, value in results.items()])
    comparison.to_csv(output / "comparison.csv", index=False)
    salamander = json.loads((workspace / "outputs/salamander_ablation/metrics.json").read_text())
    original = json.loads((baseline_output / "metrics.json").read_text())
    write_json(output / "routing_manifest.json", {
        DATASET: {"method": selected, "selection": "tuning ARI only", "checkpoint": str(output / "best.pt") if selected == "finetuned" else None,
            "holdout_ari": results[selected]["ari"], "parameters": results[selected]["parameters"]},
        "SalamanderID2025": {"method": "D_spots_local", "holdout_ari": salamander["variants"]["D_spots_local"]["ari"], "changed": False},
        "SeaTurtleID2022": {"method": "original_megadescriptor", "holdout_ari": original["holdout"]["per_dataset"]["SeaTurtleID2022"]["ari"], "changed": False},
        "TexasHornedLizards": {"method": "original_baseline_fallback", "local_score": None, "changed": False},
        "submission": "Existing CSV files are preserved. This checkpoint is gallery-only validation training, not a full-77-identity final Kaggle retrain."})
    write_json(output / "status.json", {"stage": "reporting", "best_epoch": best["epoch"]})
    del model, objective, optimizer
    torch.cuda.empty_cache()
    return metrics


def run(data_root=Path("/data/animal-clef-26-zcu-fav"), baseline_output=Path("/workspace/outputs/baseline"),
        animal_output=Path("/workspace/outputs/animal_sam_ablation"), output=Path("/workspace/outputs/lynx_finetune"), *, config=None,
        finalize_report=True):
    import fcntl

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AlreadyRunningError("Another fine-tuning process already owns this output") from exc
        result = _run(Path(data_root), Path(baseline_output), Path(animal_output), output, config or Config())
        if finalize_report:
            from .report import finalize

            finalize(output, result)
        return result
