"""Evaluate a salamander head branch and partial LightGlue fine-tuning."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.features import read_metadata, write_json
from lynx_experiments.common import DATA_ROOT
from lynx_experiments.local import file_hash
from lynx_lightglue.core import (
    Config,
    model_for_training,
    parameter_digest,
    payload,
    save_checkpoint,
)
from lynx_lightglue.data import prepare_epoch
from lynx_lightglue.pipeline import train_epoch
from salamander.data import frozen_salamanders, required_pairs
from salamander.evaluation import Thresholds, evaluate, tune
from salamander.local import MAX_KEYPOINTS, extract_local, pairwise_scores
from salamander.submission import (
    competition_pairs,
    merge_only_salamanders,
    predict_competition,
)
from tools.run_salamander_wildfusion import LOCAL, load_scores

BODY = ROOT / "outputs/salamander_ablation"
HEAD = ROOT / "outputs/salamander_heads"
OUT = ROOT / "outputs/salamander_head_lightglue"
BASELINE_CSV = ROOT / "outputs/lynx_wildfusion/submission.csv"
D = Thresholds(48.0, 24.0, 256.0)
WEIGHTS = (0.50, 0.75, 1.0)
RESCORE_MINIMUM = 6
TRAINING = Config(
    epochs=2,
    pairs_per_epoch=560,
    max_keypoints=256,
    version="salamander-yellow-superpoint-geometry-v1",
)


def read_json(path):
    return json.loads(path.read_text())


def read_features(manifest):
    return {
        name: np.load(Path(manifest["root"]) / f"{name}.npy", mmap_mode="r")
        for name in ("descriptors", "keypoints", "counts", "sizes")
    }


def head_features(data):
    records = read_json(HEAD / "crops.json")
    if (
        set(records) != set(data.image_id)
        or read_json(HEAD / "config.json")["image_ids"] != data.image_id.tolist()
    ):
        raise ValueError(
            "Head crops must cover the same image IDs and order as the ablation"
        )
    signature = file_hash(HEAD / "crops.json")
    paths = [f"spots/{image_id}.png" for image_id in data.image_id]
    arrays, manifest = extract_local(data, HEAD, paths, HEAD, "head_spots", signature)
    return (
        arrays,
        manifest,
        pd.Series([r["method"] for r in records.values()]).value_counts().to_dict(),
    )


def head_similarity(data, pairs, arrays, manifest, folder):
    matrix = np.full((len(data), len(data)), np.nan, dtype="float32")
    left, right = pairs.T
    matrix[left, right] = matrix[right, left] = 0
    np.fill_diagonal(matrix, MAX_KEYPOINTS)
    counts = arrays["counts"][pairs]
    width = counts.max(axis=1)
    present = counts.min(axis=1) > 0
    records = []
    for limit in (64, 128, 192, 256):
        selected = pairs[present & (width > limit - 64) & (width <= limit)]
        if not len(selected):
            continue
        data_arrays = {
            **arrays,
            "descriptors": arrays["descriptors"][:, :limit],
            "keypoints": arrays["keypoints"][:, :limit],
        }
        cache, run = pairwise_scores(
            data,
            selected,
            data_arrays,
            manifest,
            folder,
            f"head_{limit}",
            batch_size=64,
            force_fp32=True,
        )
        l, r = selected.T
        matrix[l, r] = matrix[r, l] = cache[l, r]
        records.append({**run, "padded_width": limit})
    return matrix, records


def replace_scores(
    data, original, pairs, features, manifest, label, folder, checkpoint=None
):
    left, right = pairs.T
    selected = pairs[original[left, right] >= RESCORE_MINIMUM]
    matrix, record = pairwise_scores(
        data,
        selected,
        features,
        manifest,
        folder,
        label,
        batch_size=64,
        checkpoint=checkpoint,
        force_fp32=True,
    )
    output = original.copy()
    l, r = selected.T
    output[l, r] = output[r, l] = matrix[l, r]
    roles = data.role.to_numpy()
    matched = (data.identity.to_numpy()[left] == data.identity.to_numpy()[right]) & (
        roles[left] != "competition_test"
    )
    record["required_pairs"] = len(pairs)
    if matched.any():
        record["true_pairs_covered"] = int(
            (matched & (original[left, right] >= RESCORE_MINIMUM)).sum()
        )
        record["true_pairs_total"] = int(matched.sum())
    return output, record


def fusion(body, head, weight):
    return np.maximum(body, weight * head)


def pair_diagnostics(predictions):
    first, second = np.triu_indices(len(predictions), 1)
    orientation = predictions.orientation.to_numpy()
    labels = predictions.identity.to_numpy()
    clusters = predictions.cluster.to_numpy()
    true = labels[first] == labels[second]
    joined = clusters[first] == clusters[second]
    same_view = orientation[first] == orientation[second]
    return {
        name: {
            "positive": int((mask & true).sum()),
            "true_joined": int((mask & true & joined).sum()),
            "false_joined": int((mask & ~true & joined).sum()),
        }
        for name, mask in (("same_view", same_view), ("cross_view", ~same_view))
    }


def record_trial(data, name, matrix, records, *, parameters=None, weight=0, epoch=None):
    if parameters is None:
        parameters, _ = tune(data, matrix, "matches")
    tuning, _ = evaluate(data, matrix, parameters, kind="matches", role="tuning")
    records[name] = {
        "tuning_ari": tuning["ari"],
        "parameters": asdict(parameters),
        "head_weight": weight,
        "epoch": epoch,
    }


def train(data, split_hash):
    source = read_json(BODY / "segmentation_manifest.json")
    root = Path(source["root"])
    originals = {row["image_id"]: row for row in read_json(root / "records.json")}
    images = [root / originals[image_id]["spot_path"] for image_id in data.image_id]
    foreground = [root / originals[image_id]["rgb_path"] for image_id in data.image_id]
    weights = {
        name: file_hash(Path(torch.hub.get_dir()) / "checkpoints" / name)
        for name in ("superpoint_v1.pth", "superpoint_lightglue_v0-1_arxiv.pth")
    }
    source_signature = file_hash(root / "records.json")
    config = {
        "experiment": payload(TRAINING),
        "split_sha256": split_hash,
        "segmentation_sha256": source_signature,
        "weights_sha256": weights,
    }
    path = OUT / "training.json"
    if path.exists() and read_json(path) != config:
        raise ValueError("Existing salamander training used other inputs")
    write_json(path, config)
    torch.manual_seed(TRAINING.seed)
    model = model_for_training(TRAINING, features="superpoint")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=TRAINING.learning_rate,
        weight_decay=TRAINING.weight_decay,
    )
    frozen = parameter_digest(model, frozen_only=True)
    initial = parameter_digest(model)
    history = []
    for epoch in range(1, TRAINING.epochs + 1):
        checkpoint = OUT / f"epoch{epoch:02}.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng_cpu"])
            torch.cuda.set_rng_state_all(saved["rng_cuda"])
            history.append(saved["history"])
            continue
        samples, manifest = prepare_epoch(
            data,
            images,
            OUT,
            epoch,
            source_signature,
            TRAINING,
            features="superpoint",
            foreground_paths=foreground,
        )
        if not manifest["superpoint_frozen_unchanged"] or set(
            manifest["config"]["source_image_ids"]
        ) - set(data[data.role.eq("gallery")].image_id):
            raise ValueError("SuperPoint training features have invalid provenance")
        history.append(
            train_epoch(model, optimizer, samples, epoch, OUT, frozen, TRAINING)
        )
        save_checkpoint(checkpoint, model, optimizer, epoch=epoch, history=history[-1])
    if (
        parameter_digest(model) == initial
        or parameter_digest(model, frozen_only=True) != frozen
    ):
        raise ValueError(
            "Fine-tuning did not change precisely the eligible LightGlue weights"
        )
    del model, optimizer
    torch.cuda.empty_cache()
    return history


def validation(data, split_hash):
    start = time.monotonic()
    scores, hashes, original = load_scores(data, BODY, split_hash)
    base = scores[LOCAL]
    features = original["model_provenance"]["D_spots_local"]["features"]
    body_arrays = read_features(features)
    pairs = required_pairs(data)
    head_arrays, head_manifest, head_crops = head_features(data)
    head, head_matching = head_similarity(data, pairs, head_arrays, head_manifest, OUT)
    np.save(OUT / "head_validation_scores.npy", head)

    trials = {}
    record_trial(data, "D", base, trials, parameters=D)
    record_trial(data, "head_only", head, trials)
    for w in WEIGHTS:
        record_trial(data, f"D_head_{w}", fusion(base, head, w), trials, weight=w)
    body_head = max(
        (f"D_head_{w}" for w in WEIGHTS), key=lambda name: trials[name]["tuning_ari"]
    )
    weight = trials[body_head]["head_weight"]
    print(
        "SALAMANDER_HEAD_TUNING",
        {name: rec["tuning_ari"] for name, rec in trials.items()},
        flush=True,
    )
    if "head_matching" not in read_json(OUT / "stage.json"):
        write_json(
            OUT / "stage.json",
            {"head_matching": head_matching, "head_crops": head_crops},
        )

    history = train(data, split_hash)
    tune_pairs = pairs[data.role.to_numpy()[pairs[:, 0]] == "tuning"]
    test_pairs = pairs[data.role.to_numpy()[pairs[:, 0]] == "holdout"]
    control, control_matching = replace_scores(
        data,
        base,
        pairs,
        body_arrays,
        features,
        "untrained_fp32",
        OUT,
    )
    record_trial(data, "D_fp32", control, trials)
    record_trial(
        data, "D_fp32_head", fusion(control, head, weight), trials, weight=weight
    )
    matching = {"control": control_matching}
    for epoch in range(1, TRAINING.epochs + 1):
        adapted, record = replace_scores(
            data,
            base,
            tune_pairs,
            body_arrays,
            features,
            f"epoch{epoch:02}_tuning",
            OUT,
            OUT / f"epoch{epoch:02}.pt",
        )
        matching[f"epoch{epoch:02}_tuning"] = record
        record_trial(data, f"trained_{epoch}", adapted, trials, epoch=epoch)
        record_trial(
            data,
            f"trained_{epoch}_head",
            fusion(adapted, head, weight),
            trials,
            weight=weight,
            epoch=epoch,
        )
        print(
            "SALAMANDER_ADAPTED_TUNING",
            epoch,
            {n: r["tuning_ari"] for n, r in trials.items() if r["epoch"] == epoch},
            flush=True,
        )

    trained = max(
        (name for name, trial in trials.items() if trial["epoch"]),
        key=lambda n: trials[n]["tuning_ari"],
    )
    winner = max(("D", body_head, trained), key=lambda name: trials[name]["tuning_ari"])
    write_json(
        OUT / "selection.json",
        {
            "winner": winner,
            "heads": body_head,
            "trained": trained,
            "tuning_trials": trials,
        },
    )
    epoch = trials[trained]["epoch"]
    adapted, matching["trained_holdout"] = replace_scores(
        data,
        base,
        test_pairs,
        body_arrays,
        features,
        f"epoch{epoch:02}_holdout",
        OUT,
        OUT / f"epoch{epoch:02}.pt",
    )
    np.save(OUT / "trained_body_holdout_scores.npy", adapted)
    evaluated = {
        "D": base,
        "head_only": head,
        body_head: fusion(base, head, weight),
        "D_fp32": control,
        "D_fp32_head": fusion(control, head, weight),
        f"trained_{epoch}": adapted,
        f"trained_{epoch}_head": fusion(adapted, head, weight),
    }
    results = {}
    for name, matrix in evaluated.items():
        parameters = Thresholds(**trials[name]["parameters"])
        measured, predictions = evaluate(data, matrix, parameters, kind="matches")
        results[name] = {
            "tuning": trials[name],
            "holdout": measured,
            "pairs": pair_diagnostics(predictions),
        }
        predictions.to_csv(OUT / f"{name}_holdout.csv", index=False)
    if not np.isclose(results["D"]["holdout"]["ari"], 0.4891036465980442):
        raise ValueError("The archived D baseline was not reproduced")
    exported = (
        winner
        if results[winner]["holdout"]["ari"] > results["D"]["holdout"]["ari"]
        else "D"
    )
    metrics = {
        "split_sha256": split_hash,
        "source_scores": hashes,
        "head_crops": head_crops,
        "head_matching": head_matching,
        "body_matching": matching,
        "training_history": history,
        "rescore_minimum": RESCORE_MINIMUM,
        "tuning_winner": winner,
        "export_variant": exported,
        "variants": results,
        "selected_epoch_sha256": file_hash(OUT / f"epoch{epoch:02}.pt"),
        "wall_time_seconds": time.monotonic() - start,
    }
    write_json(OUT / "metrics.json", metrics)
    pd.DataFrame(
        [
            {
                "variant": name,
                "tuning_ari": rec["tuning"]["tuning_ari"],
                "holdout_ari": rec["holdout"]["ari"],
                "known_top1": rec["holdout"]["known_top1_accuracy"],
                **rec["holdout"]["parameters"],
            }
            for name, rec in results.items()
        ]
    ).to_csv(OUT / "comparison.csv", index=False)
    print("SALAMANDER_VALIDATION_COMPLETE", exported, flush=True)


def export(data, split_hash):
    metrics = read_json(OUT / "metrics.json")
    if metrics["split_sha256"] != split_hash:
        raise ValueError("Export requires validation on the same split")
    lizard_path = ROOT / "outputs/lizard_local/submission_spot_checked.csv"
    lizard_info = read_json(lizard_path.parent / "spot_check_summary.json")
    if lizard_info["candidate_sha256"] != file_hash(lizard_path):
        raise ValueError("Lizard candidate does not match its recorded checksum")
    metadata, sample = read_metadata(DATA_ROOT)
    previous = pd.read_csv(BASELINE_CSV, dtype="string").fillna("")
    combined = pd.read_csv(lizard_path, dtype="string").fillna("")
    salamanders = metadata.loc[
        metadata.dataset.eq("SalamanderID2025") & metadata.split.eq("test"), "image_id"
    ]
    variant = metrics["export_variant"]
    match_manifests = {}
    if variant != "D":
        pairs = competition_pairs(data)
        manifest_path = next(
            (BODY / "competition_inference/pair_scores").glob(
                "D_spots_competition-*/manifest.json"
            )
        )
        d_manifest = read_json(manifest_path)
        if (
            d_manifest["config"]["pairs_sha256"]
            != hashlib.sha256(pairs.tobytes()).hexdigest()
        ):
            raise ValueError("Cached competition D scores use incompatible pairs")
        body = np.load(manifest_path.parent / "scores.npy", mmap_mode="r")
        unmodified = predict_competition(data, body, D)
        old = previous.set_index("image_id").loc[unmodified.image_id, "cluster"]
        if old.tolist() != unmodified.cluster.tolist():
            raise ValueError(
                "The cached competition D pipeline must reproduce the source submission"
            )
        selection = metrics["variants"][variant]["tuning"]
        epoch = selection["epoch"]
        if epoch is not None:
            checkpoint = OUT / f"epoch{epoch:02}.pt"
            if file_hash(checkpoint) != metrics["selected_epoch_sha256"]:
                raise ValueError("Selected competition checkpoint changed")
            feature_manifest = read_json(BODY / "metrics.json")["model_provenance"][
                "D_spots_local"
            ]["features"]
            body, match_manifests["body"] = replace_scores(
                data,
                body,
                pairs,
                read_features(feature_manifest),
                feature_manifest,
                "competition_body",
                OUT,
                checkpoint,
            )
        if selection["head_weight"]:
            arrays, manifest, _ = head_features(data)
            head, match_manifests["head"] = head_similarity(
                data, pairs, arrays, manifest, OUT / "competition"
            )
            body = fusion(body, head, selection["head_weight"])
        predictions = predict_competition(
            data, body, Thresholds(**selection["parameters"])
        )
        predictions.to_csv(OUT / "competition_salamanders.csv", index=False)
        combined = merge_only_salamanders(metadata, sample, combined, predictions)
    if (
        len(combined) != len(sample)
        or combined.image_id.tolist() != sample.image_id.tolist()
    ):
        raise ValueError("Combined candidate does not match sample order")
    dataset = combined.image_id.map(metadata.set_index("image_id").dataset)
    editable = dataset.isin(["TexasHornedLizards", "SalamanderID2025"])
    if not combined.loc[~editable].equals(previous.loc[~editable]):
        raise ValueError("Lynx or turtle rows changed")
    if variant == "D" and not combined[combined.image_id.isin(salamanders)].equals(
        previous[previous.image_id.isin(salamanders)]
    ):
        raise ValueError("Archived salamander rows changed")
    path = OUT / "submission.csv"
    temporary = path.with_suffix(".tmp")
    combined.to_csv(temporary, index=False)
    if not pd.read_csv(temporary, dtype="string").equals(combined.astype("string")):
        raise ValueError("Candidate round-trip failed")
    os.replace(temporary, path)
    write_json(
        OUT / "submission_manifest.json",
        {
            "rows": len(combined),
            "sha256": file_hash(path),
            "baseline_sha256": file_hash(BASELINE_CSV),
            "lizard_source_sha256": lizard_info["candidate_sha256"],
            "salamander_variant": variant,
            "actual_changed_rows": (combined.cluster != previous.cluster)
            .groupby(dataset)
            .sum()
            .to_dict(),
            "matching": match_manifests,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, split_hash = frozen_salamanders(DATA_ROOT, ROOT / "outputs/baseline")
        if args.export:
            export(data, split_hash)
        else:
            write_json(OUT / "stage.json", {})
            validation(data, split_hash)


if __name__ == "__main__":
    main()
