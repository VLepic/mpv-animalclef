"""Locally validate Qwen3-VL and a gallery-only LoRA for opposite-view salamander clusters."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, average_precision_score
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.features import write_json
from salamander.cross_view import apply_links, opposite_pairs, sha256, tune_links
from salamander.data import frozen_salamanders
from salamander.evaluation import Thresholds, evaluate
from tools.run_salamander_cross_view import pair_results
from tools.run_salamander_wildfusion import LOCAL, load_scores

SEED = 2026
EPOCHS = 2
LR = 2e-4
HARD_NEGATIVES = 3
CANDIDATES = 16
EFFECTIVE_BATCH = 16
VARIANTS = ("d", "dino", "qwen_base", "qwen_lora")


def top_candidates(scores, allowed, k):
    masked = np.where(allowed, scores, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :k]
    selection = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(selection, order, True, axis=1)
    return selection & allowed


def symmetric_candidates(scores, allowed, k):
    return top_candidates(scores, allowed, k) | top_candidates(scores.T, allowed.T, k).T


def training_examples(rows, original, projection):
    gallery = rows[rows.role.eq("gallery")]
    top, right, positive = opposite_pairs(gallery)
    if not positive.any() or positive.all():
        raise ValueError("Both training pair labels are required")
    selected = positive.copy()
    for vectors in (original, projection):
        scores = vectors[top] @ vectors[right].T
        selected |= top_candidates(
            scores,
            ~positive & positive.any(axis=1)[:, None],
            HARD_NEGATIVES,
        )
        selected |= top_candidates(
            scores.T,
            ~positive.T & positive.any(axis=0)[:, None],
            HARD_NEGATIVES,
        ).T
    i, j = np.nonzero(selected)
    return np.column_stack((top[i], right[j])), positive[i, j]


def cluster_representatives(predictions, embeddings, view):
    representatives = {}
    for label, group in predictions.groupby("cluster", sort=True):
        if group.orientation.eq(view).all():
            members = group.index.to_numpy()
            vectors = embeddings[members]
            representatives[label] = members[np.argmax(vectors @ vectors.mean(axis=0))]
    return pd.Series(representatives, dtype="int64")


def candidates(predictions, embeddings, projection, local, *, limit=CANDIDATES):
    top = cluster_representatives(predictions, embeddings, "top")
    right = cluster_representatives(predictions, embeddings, "right")
    known_top = np.char.startswith(top.index.to_numpy(dtype=str), "known_")
    known_right = np.char.startswith(right.index.to_numpy(dtype=str), "known_")
    different_known = known_top[:, None] & known_right[None, :]
    allowed = ~different_known
    md = projection[top.to_numpy()] @ projection[right.to_numpy()].T
    spots = local[np.ix_(top, right)]
    selected = allowed
    if limit is not None:
        selected = symmetric_candidates(md, allowed, limit)
        selected |= symmetric_candidates(spots, allowed & (spots > 0), limit)
    i, j = np.nonzero(selected)
    return pd.DataFrame(
        {
            "top_cluster": top.index[i],
            "right_cluster": right.index[j],
            "top_index": top.to_numpy()[i],
            "right_index": right.to_numpy()[j],
            "dino": md[i, j],
            "spot_matches": spots[i, j],
        }
    )


def reciprocal_links(pairs, score):
    ordered = pairs.sort_values(
        [score, "top_cluster", "right_cluster"], ascending=[False, True, True]
    )
    keep = ~ordered.top_cluster.duplicated() & ~ordered.right_cluster.duplicated()
    return list(
        ordered.loc[keep, ["top_cluster", "right_cluster", score]].itertuples(
            index=False, name=None
        )
    )


def record_labels(rows, candidate):
    ids = rows.image_id.to_numpy()
    labels = rows.identity.to_numpy()
    return candidate.assign(
        top_id=ids[candidate.top_index],
        right_id=ids[candidate.right_index],
        same_identity=labels[candidate.top_index] == labels[candidate.right_index],
    )


def pair_array(frame):
    return frame[["top_index", "right_index"]].to_numpy()


def evaluate_variant(baseline, pairs, name, choice, output, role):
    links = reciprocal_links(pairs, name) if choice is not None else []
    threshold = choice["threshold"] if choice is not None else None
    clusters = (
        apply_links(baseline, links, threshold)
        if choice is not None
        else baseline.cluster
    )
    for _, single_view in baseline.groupby("orientation"):
        if (
            adjusted_rand_score(single_view.cluster, clusters.loc[single_view.index])
            != 1
        ):
            raise ValueError("Reranking changed a same-view partition")
    baseline.assign(baseline_cluster=baseline.cluster, cluster=clusters).to_csv(
        output / f"{name}_{role}.csv",
        index=False,
    )
    unknown = ~baseline.is_known
    return {
        "ari": float(adjusted_rand_score(baseline.identity, clusters)),
        "unknown_ari": float(
            adjusted_rand_score(baseline.identity[unknown], clusters[unknown])
        ),
        "cluster_links": sum(score >= threshold for _, _, score in links),
        "threshold": threshold,
        "pair_ap": float(average_precision_score(pairs.same_identity, pairs[name]))
        if choice is not None
        else None,
        **pair_results(baseline, clusters),
    }


def train_epoch(reranker, pairs, labels, optimizer, rng, microbatch):
    order = rng.permutation(len(pairs))
    weight = torch.tensor(
        (~labels).sum() / labels.sum(), device=reranker.device, dtype=torch.float32
    )
    targets = torch.from_numpy(labels.astype("float32")).to(reranker.device)
    summed_loss = torch.zeros((), device=reranker.device)
    for position in range(0, len(order), EFFECTIVE_BATCH):
        block = order[position : position + EFFECTIVE_BATCH]
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(block), microbatch):
            batch = block[start : start + microbatch]
            logits = reranker.logits(pairs[batch])
            loss = F.binary_cross_entropy_with_logits(
                logits,
                targets[batch],
                pos_weight=weight,
                reduction="sum",
            )
            (loss / len(block)).backward()
            summed_loss += loss.detach()
        optimizer.step()
    mean = float(summed_loss / len(order))
    if not np.isfinite(mean):
        raise ValueError("Non-finite LoRA training loss")
    return mean


def load_inputs(data_root):
    source = ROOT / "outputs/salamander_ablation"
    dino = ROOT / "outputs/salamander_dinov2_cross_view"
    all_rows, split_hash = frozen_salamanders(data_root, ROOT / "outputs/baseline")
    scores, hashes, previous = load_scores(all_rows, source, split_hash)
    valid = all_rows.index[all_rows.role.ne("competition_test")].to_numpy()
    local = scores[LOCAL][np.ix_(valid, valid)]
    rows = all_rows.iloc[valid].reset_index(drop=True)
    manifest = json.loads((dino / "embedding_manifest.json").read_text())
    if manifest["inputs"]["ids"] != rows.image_id.tolist():
        raise ValueError("DINOv2 cache and validation rows differ")
    if manifest["embeddings_sha256"] != sha256(dino / "embeddings.npy"):
        raise ValueError("DINOv2 embedding cache checksum differs")
    embeddings = np.load(dino / "embeddings.npy", allow_pickle=False)
    weight = torch.load(dino / "projection.pt", weights_only=True, map_location="cpu")[
        "state_dict"
    ]["weight"]
    projection = embeddings @ weight.numpy().T
    projection /= np.linalg.norm(projection, axis=1, keepdims=True)
    seg = json.loads((source / "segmentation_manifest.json").read_text())
    crop_root = Path(seg["root"])
    paths = pd.read_json(crop_root / "records.json", dtype={"image_id": str}).set_index(
        "image_id"
    )
    crops = [crop_root / path for path in paths.loc[rows.image_id, "rgb_path"]]
    config = {
        "split_sha256": split_hash,
        "segmentation_signature": seg["signature"],
        "d_spots_sha256": hashes[LOCAL],
        "dino_embeddings_sha256": manifest["embeddings_sha256"],
        "dino_projection_sha256": sha256(dino / "projection.pt"),
        "baseline_ari": previous["variants"]["D_spots_local"]["ari"],
        "baseline_parameters": previous["variants"]["D_spots_local"]["parameters"],
    }
    return rows, local, embeddings, projection, crops, config


def run(args, output):
    sys.path.insert(1, str(ROOT / "models/qwen_reranker_dependencies"))
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    from salamander.vlm_reranker import (
        IMAGE_SIDE,
        INSTRUCTION,
        LORA_ALPHA,
        LORA_LAYERS,
        LORA_PROJECTIONS,
        LORA_RANK,
        MODEL,
        REVISION,
        SYSTEM,
        SalamanderReranker,
    )

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    started = time.monotonic()
    rows, local, embeddings, projection, crops, sources = load_inputs(args.data_root)
    parameters = Thresholds(**sources["baseline_parameters"])
    model_path = ROOT / "models/qwen3-vl-reranker-2b" / REVISION
    config = {
        **sources,
        "model": MODEL,
        "revision": REVISION,
        "weights_sha256": sha256(model_path / "model.safetensors"),
        "image_side": IMAGE_SIDE,
        "image_tokens_per_photo": (IMAGE_SIDE // 32) ** 2,
        "system_prompt": SYSTEM,
        "instruction": INSTRUCTION,
        "dtype": "BF16",
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_layers": LORA_LAYERS,
        "lora_projections": list(LORA_PROJECTIONS),
        "epochs": EPOCHS,
        "learning_rate": LR,
        "seed": SEED,
        "candidates_per_signal_and_direction": CANDIDATES,
        "hard_negatives_per_embedding_and_direction": HARD_NEGATIVES,
        "effective_train_batch": EFFECTIVE_BATCH,
        "train_microbatch": args.train_microbatch,
        "score_batch_size": args.score_batch_size,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "peft": version("peft"),
        "accelerate": version("accelerate"),
    }
    write_json(output / "config.json", config)
    train, train_labels = training_examples(rows, embeddings, projection)
    gallery = rows[rows.role.eq("gallery")]
    if not set(train.ravel()) <= set(gallery.index):
        raise ValueError("A training pair escaped the original gallery")
    train_frame = pd.DataFrame(
        {
            "top_index": train[:, 0],
            "right_index": train[:, 1],
            "same_identity": train_labels,
        },
    )
    record_labels(rows, train_frame).to_csv(output / "train_pairs.csv", index=False)
    _, tuning = evaluate(rows, local, parameters, kind="matches", role="tuning")
    tuning_frame = record_labels(
        rows, candidates(tuning, embeddings, projection, local)
    )
    tune_pairs = pair_array(tuning_frame)
    tune_labels = tuning_frame.same_identity
    print(
        f"Training pairs: {int(train_labels.sum())} positive, {int((~train_labels).sum())} negative",
        flush=True,
    )
    print(f"Tuning shortlist: {len(tuning_frame)} candidate cluster pairs", flush=True)

    torch.cuda.reset_peak_memory_stats()
    load_started = time.monotonic()
    reranker = SalamanderReranker(model_path, crops)
    model_load_seconds = time.monotonic() - load_started
    native_check = reranker.verify_native(train[np.flatnonzero(train_labels)[:1]])
    write_json(output / "native_check.json", native_check)
    tuning_frame["qwen_base"] = reranker.score(
        tune_pairs, args.score_batch_size, "Base tuning"
    )
    tuning_frame.to_csv(output / "tuning_candidates.csv", index=False)
    trainable = reranker.enable_lora()
    trainable_count = sum(parameter.numel() for _, parameter in trainable)
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=LR, weight_decay=0.01)
    reranker.encode(train.ravel())
    best = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.monotonic()
        loss = train_epoch(
            reranker, train, train_labels, optimizer, rng, args.train_microbatch
        )
        print(f"LoRA epoch {epoch} loss {loss:.5f}", flush=True)
        logits = reranker.score(
            tune_pairs, args.score_batch_size, f"LoRA {epoch} tuning"
        )
        ap = float(average_precision_score(tune_labels, logits))
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "tuning_ap": ap,
                "seconds": time.monotonic() - epoch_start,
            }
        )
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        if best is None or ap > best["tuning_ap"]:
            best = {
                "epoch": epoch,
                "tuning_ap": ap,
                "scores": logits,
                "weights": {
                    k: v.detach().cpu().clone()
                    for k, v in get_peft_model_state_dict(reranker.adapter).items()
                },
            }
    set_peft_model_state_dict(reranker.adapter, best["weights"])
    adapter_path = output / "adapter"
    reranker.adapter.save_pretrained(adapter_path, safe_serialization=True)
    tuning_frame["qwen_lora"] = best["scores"]
    tuning_frame.to_csv(output / "tuning_candidates.csv", index=False)

    choices, threshold_trials = {}, []
    for name in VARIANTS[1:]:
        choice, trials = tune_links(tuning, reciprocal_links(tuning_frame, name))
        choices[name] = choice
        threshold_trials.extend({"variant": name, **trial} for trial in trials)
    pd.DataFrame(threshold_trials).to_csv(output / "tuning_thresholds.csv", index=False)
    tuning_metrics = {
        name: evaluate_variant(
            tuning, tuning_frame, name, choices.get(name), output, "tuning"
        )
        for name in VARIANTS
    }
    selection = {
        "epoch": best["epoch"],
        "lora_tuning_ap": best["tuning_ap"],
        "thresholds": choices,
        "selected_by_tuning_ari": max(
            tuning_metrics, key=lambda name: tuning_metrics[name]["ari"]
        ),
    }
    write_json(output / "selection.json", selection)

    control, holdout = evaluate(rows, local, parameters, kind="matches")
    if not np.isclose(control["ari"], sources["baseline_ari"], rtol=0, atol=1e-12):
        raise ValueError("The archived D holdout ARI was not reproduced")
    holdout_frame = candidates(holdout, embeddings, projection, local)
    holdout_pairs = pair_array(holdout_frame)
    print(
        f"Holdout shortlist: {len(holdout_frame)} candidate cluster pairs", flush=True
    )
    with reranker.adapter.disable_adapter():
        holdout_frame["qwen_base"] = reranker.score(
            holdout_pairs, args.score_batch_size, "Base holdout"
        )
    holdout_frame["qwen_lora"] = reranker.score(
        holdout_pairs, args.score_batch_size, "LoRA holdout"
    )
    holdout_frame = record_labels(rows, holdout_frame)
    holdout_frame.to_csv(output / "holdout_candidates.csv", index=False)
    holdout_metrics = {
        name: evaluate_variant(
            holdout, holdout_frame, name, choices.get(name), output, "holdout"
        )
        for name in VARIANTS
    }
    comparison = pd.DataFrame(
        [
            {"variant": name, "tuning_ari": tuning_metrics[name]["ari"], **result}
            for name, result in holdout_metrics.items()
        ]
    )
    comparison.to_csv(output / "comparison.csv", index=False)
    write_json(
        output / "metrics.json",
        {
            "status": "complete",
            "finished_utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "configuration": config,
            "selection": selection,
            "native_cache_check": native_check,
            "train_pairs": {
                "positive": int(train_labels.sum()),
                "negative": int((~train_labels).sum()),
                "positive_identities": int(
                    rows.iloc[train[train_labels, 0]].identity.nunique()
                ),
            },
            "tuning_candidates": {
                "pairs": len(tuning_frame),
                "positive": int(tune_labels.sum()),
            },
            "holdout_candidates": {
                "pairs": len(holdout_frame),
                "positive": int(holdout_frame.same_identity.sum()),
            },
            "device": torch.cuda.get_device_name(),
            "peak_torch_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "model_load_seconds": model_load_seconds,
            "trainable_parameters": trainable_count,
            "adapter_sha256": sha256(adapter_path / "adapter_model.safetensors"),
            "tuning": tuning_metrics,
            "holdout": holdout_metrics,
        },
    )
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav")
    )
    parser.add_argument("--train-microbatch", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.train_microbatch < 1 or args.score_batch_size < 1:
        parser.error("Batch sizes must be positive")
    output = ROOT / "outputs/salamander_vlm_reranker"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)
