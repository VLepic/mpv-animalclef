"""Frozen DINOv2 features, a learned projection and reciprocal cross-view links."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import adjusted_rand_score, average_precision_score
from torch import nn
from torch.nn import functional as F

from baseline.features import write_json

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SIDE = 336
PROJECTION_DIM = 128
TEMPERATURE = 0.07
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01
SEED = 2026
CHECKPOINT_EPOCHS = (1, 2, 4, 8, 16, 32, 64, 96, 128)


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def embed_crops(rows, segmentation, model_dir, output, *, device, batch_size):
    root = Path(segmentation["root"])
    records = pd.read_json(root / "records.json", dtype={"image_id": str}).set_index(
        "image_id"
    )
    if segmentation["status"] != "complete" or not records.index.is_unique:
        raise ValueError("Incomplete salamander segmentation")
    if not rows.split.eq("train").all():
        raise ValueError("Validation features only use the labeled split")
    paths = [root / path for path in records.loc[rows.image_id, "rgb_path"]]
    inputs = {
        "model": MODEL,
        "revision": REVISION,
        "weights_sha256": sha256(model_dir / "model.safetensors"),
        "model_config_sha256": sha256(model_dir / "config.json"),
        "processor_config_sha256": sha256(model_dir / "preprocessor_config.json"),
        "segmentation_signature": segmentation["signature"],
        "rgb_sha256": hashlib.sha256(
            "\n".join(sha256(path) for path in paths).encode()
        ).hexdigest(),
        "ids": rows.image_id.tolist(),
        "image_side": SIDE,
        "preprocessing": "SAM RGB, bicubic contain with black padding and model mean/std",
        "embedding": "L2-normalized final CLS",
        "precision": "FP32",
    }
    cache = output / "embeddings.npy"
    manifest = output / "embedding_manifest.json"
    if cache.is_file() and manifest.is_file():
        saved = json.loads(manifest.read_text())
        if saved["inputs"] == inputs and sha256(cache) == saved["embeddings_sha256"]:
            print("DINOv2 embedding cache verified", flush=True)
            return np.load(cache, allow_pickle=False), saved

    from importlib.metadata import version

    from transformers import Dinov2Model

    processor = json.loads((model_dir / "preprocessor_config.json").read_text())
    mean = torch.tensor(processor["image_mean"], device=device)[None, :, None, None]
    std = torch.tensor(processor["image_std"], device=device)[None, :, None, None]
    model, info = Dinov2Model.from_pretrained(
        model_dir,
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("DINOv2 did not load all pretrained weights")
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    batches = []
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            images = []
            for path in paths[offset : offset + batch_size]:
                with Image.open(path) as image:
                    fitted = ImageOps.pad(
                        image.convert("RGB"),
                        (SIDE, SIDE),
                        Image.Resampling.BICUBIC,
                    )
                    images.append(np.asarray(fitted))
            pixels = torch.from_numpy(np.stack(images)).to(device, dtype=torch.float32)
            pixels = (pixels.permute(0, 3, 1, 2) / 255 - mean) / std
            cls = model(pixel_values=pixels).last_hidden_state[:, 0]
            batches.append(F.normalize(cls, dim=1).cpu().numpy())
            completed = offset + len(images)
            if completed % 128 == 0 or completed == len(paths):
                print(f"DINOv2 embeddings {completed}/{len(paths)}", flush=True)
    vectors = np.concatenate(batches)
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1
    ):
        raise ValueError("Non-finite or non-normalized DINOv2 embeddings")
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, vectors, allow_pickle=False)
    temporary.replace(cache)
    saved = {
        "inputs": inputs,
        "embeddings_sha256": sha256(cache),
        "dimension": vectors.shape[1],
        "count": len(vectors),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "peak_torch_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda"
        else None,
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
    }
    write_json(manifest, saved)
    return vectors, saved


def opposite_pairs(rows):
    top = rows[rows.orientation.eq("top")]
    right = rows[rows.orientation.eq("right")]
    hits = top.identity.to_numpy()[:, None] == right.identity.to_numpy()[None, :]
    return top.index.to_numpy(), right.index.to_numpy(), hits


def projection_ap(rows, vectors):
    top, right, hits = opposite_pairs(rows)
    return float(
        average_precision_score(hits.ravel(), (vectors[top] @ vectors[right].T).ravel())
    )


def fit_projection(rows, vectors):
    """Only gallery labels enter the loss. Checkpoints are ranked on tuning AP."""
    torch.manual_seed(SEED)
    gallery = rows[rows.role.eq("gallery")]
    tuning = rows[rows.role.eq("tuning")]
    top, right, pairs = opposite_pairs(gallery)
    top_vectors, right_vectors = (
        torch.from_numpy(vectors[top]),
        torch.from_numpy(vectors[right]),
    )
    hits = torch.from_numpy(pairs)
    if not hits.any() or hits.all():
        raise ValueError(
            "Metric learning needs both same- and different-identity pairs"
        )
    head = nn.Linear(vectors.shape[1], PROJECTION_DIM, bias=False)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    top_has_match, right_has_match = hits.any(1), hits.any(0)
    all_vectors = torch.from_numpy(vectors)
    tuning_top, tuning_right, tuning_hits = opposite_pairs(tuning)
    tuning_top_vectors = torch.from_numpy(vectors[tuning_top])
    tuning_right_vectors = torch.from_numpy(vectors[tuning_right])
    history = []
    best = None
    for epoch in range(1, CHECKPOINT_EPOCHS[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        similarity = (
            F.normalize(head(top_vectors), dim=1)
            @ F.normalize(head(right_vectors), dim=1).T
        )
        logits = similarity / TEMPERATURE
        left = hits[top_has_match]
        right_positives = hits.T[right_has_match]
        loss_top = -(F.log_softmax(logits[top_has_match], dim=1) * left).sum(
            1
        ) / left.sum(1)
        loss_right = -(
            F.log_softmax(logits.T[right_has_match], dim=1) * right_positives
        ).sum(1) / right_positives.sum(1)
        loss = (loss_top.mean() + loss_right.mean()) / 2
        if not loss.isfinite():
            raise ValueError("Projection loss is not finite")
        loss.backward()
        optimizer.step()
        if epoch in CHECKPOINT_EPOCHS:
            with torch.inference_mode():
                tuned = (
                    F.normalize(head(tuning_top_vectors), dim=1)
                    @ F.normalize(head(tuning_right_vectors), dim=1).T
                )
            ap = float(
                average_precision_score(tuning_hits.ravel(), tuned.numpy().ravel())
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(loss.detach()),
                    "tuning_cross_view_ap": ap,
                }
            )
            if best is None or ap > best["tuning_cross_view_ap"]:
                best = {
                    **history[-1],
                    "state_dict": {
                        k: v.detach().clone() for k, v in head.state_dict().items()
                    },
                }
    head.load_state_dict(best["state_dict"])
    with torch.inference_mode():
        projected = F.normalize(head(all_vectors), dim=1).numpy()
    counts = {
        "gallery_images": len(gallery),
        "gallery_identities": int(gallery.identity.nunique()),
        "train_positive_pairs": int(pairs.sum()),
        "train_negative_pairs": int(pairs.size - pairs.sum()),
        "train_paired_identities": int(
            rows.loc[top[hits.any(1).numpy()], "identity"].nunique()
        ),
        "tuning_positive_pairs": int(tuning_hits.sum()),
    }
    return projected, best, pd.DataFrame(history), counts


def reciprocal_links(predictions, vectors):
    """Propose disjoint links between single-view clusters, protecting known IDs."""
    views = {"top": [], "right": []}
    for label, group in predictions.groupby("cluster", sort=True):
        orientations = group.orientation.unique()
        if len(orientations) == 1 and orientations[0] in views:
            center = vectors[group.index].mean(axis=0)
            norm = np.linalg.norm(center)
            if norm > 0:
                views[orientations[0]].append((label, center / norm))
    top, right = views["top"], views["right"]
    if not top or not right:
        return []
    scores = (
        np.stack([center for _, center in top])
        @ np.stack([center for _, center in right]).T
    )
    known_top = np.array([label.startswith("known_") for label, _ in top])
    known_right = np.array([label.startswith("known_") for label, _ in right])
    scores[known_top[:, None] & known_right[None, :]] = -np.inf
    nearest_right = scores.argmax(axis=1)
    nearest_top = scores.argmax(axis=0)
    links = [
        (top[i][0], right[j][0], float(scores[i, j]))
        for i, j in enumerate(nearest_right)
        if nearest_top[j] == i and np.isfinite(scores[i, j])
    ]
    return sorted(links, key=lambda link: (-link[2], link[0], link[1]))


def apply_links(predictions, links, threshold):
    rename = {}
    for top, right, score in links:
        if score >= threshold:
            source, target = (
                (top, right) if right.startswith("known_") else (right, top)
            )
            rename[source] = target
    return predictions.cluster.replace(rename)


def tune_links(predictions, links):
    trials = []
    for threshold in sorted({score for _, _, score in links}, reverse=True):
        partition = apply_links(predictions, links, threshold)
        trials.append(
            {
                "threshold": threshold,
                "links": sum(score >= threshold for _, _, score in links),
                "tuning_ari": float(
                    adjusted_rand_score(predictions.identity, partition)
                ),
            }
        )
    if not trials:
        raise ValueError("No reciprocal cross-view links on tuning")
    # A link-using candidate is evaluated separately from the original D control.
    return max(
        trials, key=lambda trial: (trial["tuning_ari"], trial["threshold"])
    ), trials
