"""Train a local SuperPoint transformer and compare its opposite-view links with D."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.features import write_json
from salamander.cross_view import sha256, tune_links
from salamander.evaluation import Thresholds, evaluate
from salamander.spot_pair_transformer import (
    DEPTH,
    DROPOUT,
    HEADS,
    WIDTH,
    SpotPairTransformer,
    load_spot_tokens,
)
from tools.run_salamander_vlm_reranker import (
    candidates,
    evaluate_variant,
    load_inputs,
    pair_array,
    reciprocal_links,
    record_labels,
)

SEED = 2026
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.02
CHECKPOINTS = (1, 2, 4, 8, 12)
VLM = ROOT / "outputs/salamander_vlm_reranker"


def archived_pairs(path, rows, left_role, right_role):
    frame = pd.read_csv(path, dtype={"top_id": str, "right_id": str})
    pairs = pair_array(frame)
    top, right = rows.iloc[pairs[:, 0]], rows.iloc[pairs[:, 1]]
    if (
        top.image_id.tolist() != frame.top_id.tolist()
        or right.image_id.tolist() != frame.right_id.tolist()
        or not top.role.eq(left_role).all()
        or not right.role.eq(right_role).all()
        or not top.orientation.eq("top").all()
        or not right.orientation.eq("right").all()
        or not np.array_equal(
            top.identity.to_numpy() == right.identity.to_numpy(), frame.same_identity
        )
    ):
        raise ValueError("The archived pair split, views, or labels differ")
    return frame


@torch.no_grad()
def score(model, tokens, pairs, batch_size):
    model.eval()
    scores = np.concatenate(
        [
            tokens.logits(model, pairs[i : i + batch_size]).cpu().numpy()
            for i in range(0, len(pairs), batch_size)
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("The transformer produced non-finite logits")
    return scores


def train(model, tokens, training, checkpoint_pairs, args):
    rng = np.random.default_rng(SEED)
    pairs = pair_array(training)
    labels = torch.tensor(
        training.same_identity.to_numpy(copy=True),
        device=tokens.device,
        dtype=torch.float32,
    )
    pos_weight = (len(labels) - labels.sum()) / labels.sum()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    best = None
    for epoch in range(1, CHECKPOINTS[-1] + 1):
        started = time.monotonic()
        model.train()
        permutation = rng.permutation(len(pairs))
        total = torch.zeros((), device=tokens.device)
        for offset in range(0, len(pairs), args.train_batch):
            batch = permutation[offset : offset + args.train_batch]
            optimizer.zero_grad(set_to_none=True)
            logits = tokens.logits(model, pairs[batch])
            loss = F.binary_cross_entropy_with_logits(
                logits, labels[batch], pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.detach() * len(batch)
        average = (total / len(pairs)).item()
        if not np.isfinite(average):
            raise ValueError("Non-finite training loss")
        record = {"epoch": epoch, "train_loss": average, "tuning_ap_shortlist": None}
        if epoch in CHECKPOINTS:
            logits = score(
                model, tokens, pair_array(checkpoint_pairs), args.score_batch
            )
            ap = float(average_precision_score(checkpoint_pairs.same_identity, logits))
            record["tuning_ap_shortlist"] = ap
            if best is None or ap > best["tuning_ap_shortlist"]:
                best = {
                    **record,
                    "weights": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                }
        record["seconds"] = time.monotonic() - started
        history.append(record)
        print(
            f"Epoch {epoch} · loss {average:.5f} · tuning AP {record['tuning_ap_shortlist']}",
            flush=True,
        )
    model.load_state_dict(best["weights"])
    return best, pd.DataFrame(history)


def score_clusters(
    rows,
    predictions,
    embeddings,
    projection,
    local,
    shortlist,
    model,
    tokens,
    batch_size,
):
    broad = record_labels(
        rows, candidates(predictions, embeddings, projection, local, limit=None)
    )
    broad["sp_transformer"] = score(model, tokens, pair_array(broad), batch_size)
    key = ["top_cluster", "right_cluster"]
    limited = broad.set_index(key).loc[shortlist.set_index(key).index].reset_index()
    if not np.array_equal(pair_array(limited), pair_array(shortlist)):
        raise ValueError("The Qwen shortlist representatives differ")
    return broad, limited


def retrieval_diagnostics(rows, query, local, model, tokens, batch_size):
    gallery = rows[rows.role.eq("gallery")]
    identities = (
        query.identity.to_numpy()[:, None] == gallery.identity.to_numpy()[None, :]
    )
    qv, gv = (
        query.orientation.to_numpy()[:, None],
        gallery.orientation.to_numpy()[None, :],
    )
    opposite = ((qv == "top") & (gv == "right")) | ((qv == "right") & (gv == "top"))
    selected = (identities & opposite).any(axis=1) & ~(identities & (qv == gv)).any(
        axis=1
    )
    qindex, gindex = np.nonzero(opposite[selected])
    pairs = np.column_stack(
        (query.index[selected].to_numpy()[qindex], gallery.index.to_numpy()[gindex])
    )
    difference = np.full((int(selected.sum()), len(gallery)), -np.inf, dtype="float32")
    difference[qindex, gindex] = score(model, tokens, pairs, batch_size)
    initial = local[np.ix_(query.index[selected], gallery.index)]
    initial = np.where(opposite[selected] & (initial > 0), initial, -np.inf)
    truth = identities[selected]
    results = {}
    for name, similarities in (("d", initial), ("sp_transformer", difference)):
        order = np.argsort(-similarities, axis=1, kind="stable")[:, :20]
        hits = np.take_along_axis(truth, order, axis=1) & np.isfinite(
            np.take_along_axis(similarities, order, axis=1)
        )
        results[name] = {
            "top1": int(hits[:, 0].sum()),
            "top20": int(hits.any(axis=1).sum()),
        }
    return {
        "eligible_queries": int(selected.sum()),
        "cross_view_pairs": len(pairs),
        **results,
    }


def measure(baseline, sets, choices, output, role):
    variants = {"d": (sets["sp_all"], None)}
    variants.update((name, (frame, choices[name])) for name, frame in sets.items())
    return {
        name: evaluate_variant(
            baseline,
            frame.rename(columns={"sp_transformer": name}),
            name,
            choice,
            output,
            role,
        )
        for name, (frame, choice) in variants.items()
    }


def run(args, output):
    started = time.monotonic()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows, local, embeddings, projection, _, sources = load_inputs(args.data_root)
    spot_source = ROOT / "outputs/salamander_ablation"
    tokens, feature_manifest = load_spot_tokens(rows, spot_source, device)
    training = archived_pairs(VLM / "train_pairs.csv", rows, "gallery", "gallery")
    validation = archived_pairs(VLM / "tuning_candidates.csv", rows, "tuning", "tuning")
    model = SpotPairTransformer().to(device)
    model_parameters = sum(p.numel() for p in model.parameters())
    config = {
        **sources,
        "superpoint_signature": feature_manifest["signature"],
        "superpoint_sha256": feature_manifest["cache_sha256"],
        "superpoint_max_keypoints": feature_manifest["max_points"],
        "architecture": {
            "width": WIDTH,
            "heads": HEADS,
            "blocks": DEPTH,
            "dropout": DROPOUT,
        },
        "parameters": model_parameters,
        "seed": SEED,
        "deterministic_algorithms": True,
        "cudnn_sdpa": False,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_norm_limit": 1.0,
        "checkpoints": CHECKPOINTS,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "dtype": "BF16 autocast" if device.type == "cuda" else "FP32",
        "torch": torch.__version__,
        "train_batch": args.train_batch,
        "score_batch": args.score_batch,
        "train_pairs_sha256": sha256(VLM / "train_pairs.csv"),
        "tuning_shortlist_sha256": sha256(VLM / "tuning_candidates.csv"),
    }
    write_json(output / "config.json", config)
    print(
        f"Training {model_parameters} parameters on {len(training)} gallery pairs",
        flush=True,
    )
    best, history = train(model, tokens, training, validation, args)
    history.to_csv(output / "training_history.csv", index=False)
    checkpoint = output / "model.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(best, temporary)
    temporary.replace(checkpoint)

    parameters = Thresholds(**sources["baseline_parameters"])
    _, tuning = evaluate(rows, local, parameters, kind="matches", role="tuning")
    broad, limited = score_clusters(
        rows,
        tuning,
        embeddings,
        projection,
        local,
        validation,
        model,
        tokens,
        args.score_batch,
    )
    tuning_sets = {"sp_all": broad, "sp_shortlist": limited}
    choices, trials = {}, []
    for name, frame in tuning_sets.items():
        choices[name], searched = tune_links(
            tuning, reciprocal_links(frame, "sp_transformer")
        )
        trials.extend({"variant": name, **trial} for trial in searched)
    pd.DataFrame(trials).to_csv(output / "tuning_thresholds.csv", index=False)
    tuning_metrics = measure(tuning, tuning_sets, choices, output, "tuning")
    broad.to_csv(output / "tuning_candidates.csv", index=False)
    selector = {
        "epoch": best["epoch"],
        "epoch_tuning_ap": best["tuning_ap_shortlist"],
        "thresholds": choices,
        "selected_by_tuning_ari": max(
            tuning_metrics, key=lambda name: tuning_metrics[name]["ari"]
        ),
    }
    write_json(output / "selection.json", selector)

    control, holdout = evaluate(rows, local, parameters, kind="matches")
    if not np.isclose(control["ari"], sources["baseline_ari"], rtol=0, atol=1e-12):
        raise ValueError("The archived D holdout ARI was not reproduced")
    previous = archived_pairs(
        VLM / "holdout_candidates.csv", rows, "holdout", "holdout"
    )
    wide_holdout, shortlist_holdout = score_clusters(
        rows,
        holdout,
        embeddings,
        projection,
        local,
        previous,
        model,
        tokens,
        args.score_batch,
    )
    holdout_metrics = measure(
        holdout,
        {"sp_all": wide_holdout, "sp_shortlist": shortlist_holdout},
        choices,
        output,
        "holdout",
    )
    wide_holdout.to_csv(output / "holdout_candidates.csv", index=False)
    shortlist_holdout[["top_cluster", "right_cluster", "sp_transformer"]].to_csv(
        output / "holdout_shortlist_scores.csv",
        index=False,
    )
    lookup = {
        role: retrieval_diagnostics(
            rows, baseline, local, model, tokens, args.score_batch
        )
        for role, baseline in (("tuning", tuning), ("holdout", holdout))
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
            "config": config,
            "selection": selector,
            "train_pairs": {
                "positive": int(training.same_identity.sum()),
                "negative": int((~training.same_identity).sum()),
            },
            "candidate_counts": {
                "tuning": {"all": len(broad), "shortlist": len(limited)},
                "holdout": {
                    "all": len(wide_holdout),
                    "shortlist": len(shortlist_holdout),
                },
            },
            "elapsed_seconds": time.monotonic() - started,
            "peak_torch_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
            if device.type == "cuda"
            else None,
            "checkpoint_sha256": sha256(checkpoint),
            "cross_view_gallery_lookup": lookup,
            "tuning": tuning_metrics,
            "holdout": holdout_metrics,
        },
    )
    print(comparison.to_string(index=False), flush=True)
    print("Gallery lookup", json.dumps(lookup), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav")
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--train-batch", type=int, default=24)
    parser.add_argument("--score-batch", type=int, default=128)
    args = parser.parse_args()
    if args.train_batch < 1 or args.score_batch < 1:
        parser.error("Batch sizes must be positive")
    output = ROOT / "outputs/salamander_spot_transformer"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)
