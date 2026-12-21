"""Refit the frozen recipe on all labelled lynxes, without another holdout score."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from animal_ablation.data import frozen_dataset
from baseline.features import write_json
from .core import (AlreadyRunningError, BalancedBatches, Config, Images, configure_trainable,
    frozen_digest, learning_rate_factor, load_trainable, save_checkpoint, training_mode)


def final_training_rows(data):
    """The final fit may use former validation rows, but never competition test."""
    final = data.copy()
    final["validation_role"] = final.role
    final.loc[final.split.eq("train"), "role"] = "gallery"
    if final.loc[final.split.eq("test"), "role"].ne("competition_test").any():
        raise ValueError("Competition test must stay outside final training")
    return final


def _run(data_root, baseline_output, animal_output, output):
    import timm
    from wildlife_tools.train import ArcFaceLoss

    metrics = json.loads((output / "metrics.json").read_text())
    if metrics["status"] != "complete" or metrics["selected_by_tuning"] != "finetuned":
        raise ValueError("Final refit requires a completed, tuning-selected fine-tuned recipe")
    if metrics["variants"]["finetuned"]["ari"] <= metrics["variants"]["pretrained"]["ari"]:
        raise ValueError("The trained recipe did not improve the frozen holdout")
    cfg = Config(**metrics["config"])
    target_epochs = int(metrics["best_epoch"])
    torch.set_num_threads(8)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    data, split_hash = frozen_dataset(data_root, baseline_output, "LynxID2025")
    if split_hash != metrics["split_sha256"]:
        raise ValueError("Validation split changed before final refit")
    final = final_training_rows(data)
    rows = final[final.split.eq("train")]
    classes = {str(identity): i for i, identity in enumerate(sorted(rows.identity.astype(str).unique()))}
    final_output = output / "final_all_train"
    final_output.mkdir(parents=True, exist_ok=True)
    paths_by_id = json.loads((output / "crop_paths.json").read_text())
    paths = [Path(paths_by_id[str(image_id)]) for image_id in data.image_id]
    signature = hashlib.sha256(json.dumps({"validation_signature": metrics["signature"],
        "training_ids": rows.image_id.tolist(), "target_epochs": target_epochs,
        "purpose": "final_all_labelled_train_no_holdout_evaluation"}, sort_keys=True).encode()).hexdigest()
    if (final_output / "manifest.json").exists():
        manifest = json.loads((final_output / "manifest.json").read_text())
        if manifest["signature"] != signature:
            raise ValueError("Existing final refit belongs to another recipe")
        return metrics
    rows.to_csv(final_output / "training_rows.csv", index=False)
    write_json(final_output / "config.json", {"signature": signature, "config": asdict(cfg),
        "epochs_fixed_from_tuning": target_epochs, "training_images": len(rows), "training_identities": len(classes),
        "holdout_score_for_this_checkpoint": None, "competition_test_rows_used": 0})
    model = timm.create_model(f"hf-hub:{cfg.model_id}@{cfg.revision}", pretrained=True, num_classes=0).cuda()
    configure_trainable(model)
    frozen_before = frozen_digest(model)
    objective = ArcFaceLoss(num_classes=len(classes), embedding_size=1536,
        margin=cfg.arcface_margin, scale=cfg.arcface_scale).cuda()
    source = json.loads((animal_output / "LynxID2025/metrics.json").read_text())
    features = np.load(Path(source["masked_cache_dir"]) / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    with torch.no_grad():
        centers = np.stack([features[rows.index[rows.identity.eq(identity)]].mean(axis=0) for identity in classes])
        objective.loss.W.copy_(torch.nn.functional.normalize(torch.from_numpy(centers).cuda(), dim=1).T)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.backbone_lr, "base_lr": cfg.backbone_lr},
        {"params": objective.parameters(), "lr": cfg.objective_lr, "base_lr": cfg.objective_lr, "weight_decay": .0001},
    ], weight_decay=cfg.weight_decay)
    images = Images(final, paths, rows.index.to_numpy(), training=True, classes=classes,
        augmentation_policy=cfg.augmentation_policy)
    steps_per_epoch = math.ceil(math.ceil(len(images)/cfg.batch_size) / cfg.accumulation)
    validation_steps = math.ceil(math.ceil(metrics["training_images"]/cfg.batch_size) / cfg.accumulation)
    # Preserve the validated epoch-relative LR curve; do not compress it to 3 epochs.
    warmup = max(1, round(cfg.warmup_steps*steps_per_epoch/validation_steps))
    horizon = cfg.epochs * steps_per_epoch
    schedule = {"warmup_updates": warmup, "schedule_horizon_epochs": cfg.epochs,
        "steps_per_epoch": steps_per_epoch, "fixed_training_epochs": target_epochs,
        "policy": "Preserve the validated epoch-relative learning-rate schedule"}
    configuration = json.loads((final_output / "config.json").read_text())
    configuration["learning_rate_schedule"] = schedule
    write_json(final_output / "config.json", configuration)
    start, step, history = 1, 0, []
    if (final_output / "last.pt").exists():
        saved = torch.load(final_output / "last.pt", map_location="cpu", weights_only=True)
        if saved["signature"] != signature or saved["frozen_digest"] != frozen_before:
            raise ValueError("Final refit resume provenance differs")
        load_trainable(model, saved)
        objective.load_state_dict(saved["objective"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state_all(saved["rng_cuda"])
        start, step, history = saved["epoch"]+1, saved["global_step"], saved["history"]
    for epoch in range(start, target_epochs+1):
        training_mode(model)
        sampler = BalancedBatches(images.labels, cfg.batch_size, cfg.images_per_identity, cfg.seed, epoch)
        loader = DataLoader(images, batch_sampler=sampler, num_workers=cfg.workers, pin_memory=True,
            generator=torch.Generator().manual_seed(cfg.seed+epoch))
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for index, (batch, labels) in enumerate(loader):
            batch, labels = batch.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embeddings = model(batch)
            loss = objective(embeddings.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Final refit loss is not finite")
            divisor = min(cfg.accumulation, len(sampler)-(index//cfg.accumulation)*cfg.accumulation)
            (loss/divisor).backward()
            losses.append(float(loss.detach()))
            if (index+1) % cfg.accumulation == 0 or index+1 == len(sampler):
                torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], cfg.clip_norm, error_if_nonfinite=True)
                factor = learning_rate_factor(step, horizon, warmup)
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"]*factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            if (index+1) % 64 == 0 or index+1 == len(sampler):
                write_json(output / "status.json", {"stage": "final_all_train", "epoch": epoch,
                    "fixed_epochs": target_epochs, "batch": index+1, "batches": len(sampler),
                    "training_images": len(rows), "training_identities": len(classes), "mean_loss": float(np.mean(losses))})
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "optimizer_steps": step})
        pd.DataFrame(history).to_csv(final_output / "history.csv", index=False)
        save_checkpoint(final_output / "last.pt", model, objective=objective, optimizer=optimizer,
            metadata={"signature": signature, "config": asdict(cfg), "epoch": epoch, "global_step": step,
                "history": history, "frozen_digest": frozen_before})
        print("FINAL_ALL_TRAIN_EPOCH", epoch, target_epochs, history[-1], flush=True)
    if frozen_digest(model) != frozen_before:
        raise AssertionError("Frozen parameters changed during final refit")
    save_checkpoint(final_output / "model.pt", model, metadata={"signature": signature, "config": asdict(cfg),
        "epoch": target_epochs, "classes": classes, "frozen_digest": frozen_before,
        "parameters": metrics["variants"]["finetuned"]["parameters"],
        "purpose": "final_all_labelled_train", "holdout_ari_for_this_checkpoint": None,
        "learning_rate_schedule": schedule})
    with (final_output / "model.pt").open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {"status": "complete", "signature": signature, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(final_output / "model.pt"), "checkpoint_sha256": checksum,
        "training_images": len(rows), "training_identities": len(classes), "epochs": target_epochs,
        "learning_rate_schedule": schedule, "optimizer_steps": step,
        "recipe_selected_on_tuning_before_final_refit": True, "competition_test_rows_used": 0,
        "frozen_parameters_unchanged": True, "holdout_score_for_this_checkpoint": None,
        "validation_checkpoint": metrics["checkpoint"], "validation_checkpoint_holdout_ari": metrics["variants"]["finetuned"]["ari"],
        "note": "The final model uses former tuning and holdout rows for training. Its own holdout score is not reported."}
    write_json(final_output / "manifest.json", manifest)
    metrics["final_fit"] = manifest
    write_json(output / "metrics.json", metrics)
    routing = json.loads((output / "routing_manifest.json").read_text())
    routing["LynxID2025"].update(checkpoint=manifest["checkpoint"],
        validation_checkpoint=metrics["checkpoint"], validation_checkpoint_holdout_ari=manifest["validation_checkpoint_holdout_ari"],
        final_checkpoint_holdout_ari=None, training_images=len(rows), training_identities=len(classes))
    routing["LynxID2025"].pop("holdout_ari", None)
    routing["submission"] = "Final lynx encoder is ready; existing submission CSV files are preserved. No Kaggle upload performed."
    write_json(output / "routing_manifest.json", routing)
    del model, objective, optimizer
    torch.cuda.empty_cache()
    return metrics


def run(data_root, baseline_output, animal_output, output):
    import fcntl

    output = Path(output)
    with (output / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AlreadyRunningError("Another lynx training process is running") from exc
        result = _run(Path(data_root), Path(baseline_output), Path(animal_output), output)
        from .report import finalize

        finalize(output, result)
        return result
