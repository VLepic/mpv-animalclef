"""Train the original native LightGlue assignment with geometric supervision.

The balanced positive/dustbin NLL follows cvg/glue-factory/models/utils/losses.py.
Inference remains the same native model and the existing verified padded matcher.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    seed: int = 2026
    epochs: int = 6
    patience: int = 2
    min_delta: float = 0.0001
    pairs_per_epoch: int = 1256
    accumulation: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    clip_norm: float = 1.0
    max_keypoints: int = 512
    canvas_size: int = 512
    positive_pixels: float = 3.0
    negative_pixels: float = 6.0
    minimum_positive_matches: int = 8
    foreground_erosion: int = 5
    train_blocks: tuple = (6, 7, 8)
    match_confidence: float = 0.65
    version: str = "lynx-lg-frozen-aliked-homography-v1"


def payload(config):
    result = asdict(config)
    result["train_blocks"] = list(config.train_blocks)
    return result


def parameter_digest(model, *, frozen_only=False):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if frozen_only and parameter.requires_grad:
            continue
        value.update(name.encode())
        value.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def configure_trainable(model, config=Config()):
    if len(model.transformers) != 9:
        raise ValueError("Unexpected LightGlue architecture")
    prefixes = tuple(f"transformers.{i}." for i in config.train_blocks) + (
        "log_assignment.8.",
    )
    names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if parameter.requires_grad:
            names.append(name)
    if not names:
        raise ValueError("No trainable matcher parameters")
    return names


def model_for_training(config=Config(), *, features="aliked"):
    from lightglue import LightGlue

    model = LightGlue(
        features=features,
        depth_confidence=-1,
        width_confidence=-1,
        mp=False,
        flash=False,
    ).cuda()
    configure_trainable(model, config)
    return model


def assignment_scores(model, first, second):
    captured = []
    handle = model.log_assignment[-1].register_forward_hook(
        lambda _module, _args, output: captured.append(output[0])
    )
    try:
        model({"image0": first, "image1": second})
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Native matcher did not produce exactly one final assignment")
    return captured[0]


def assignment_nll(scores, matches0, matches1):
    """Ignore -2 labels; -1 denotes a truly unmatched foreground feature."""
    if (
        scores.shape[:2] != (matches0.shape[0], matches0.shape[1] + 1)
        or scores.shape[2] != matches1.shape[1] + 1
    ):
        raise ValueError("Assignment and label shapes differ")
    losses = []
    for batch in range(len(scores)):
        m0, m1 = matches0[batch], matches1[batch]
        rows = torch.where(m0 >= 0)[0]
        positive = (
            -scores[batch, rows, m0[rows]].mean()
            if len(rows)
            else scores[batch, 0, 0] * 0
        )
        negative = torch.cat(
            [scores[batch, :-1, -1][m0 == -1], scores[batch, -1, :-1][m1 == -1]]
        )
        negative = -negative.mean() if len(negative) else positive * 0
        losses.append(0.5 * positive + 0.5 * negative)
    return torch.stack(losses).mean()


def save_checkpoint(path, model, optimizer, **metadata):
    path = Path(path)
    value = {
        **metadata,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def feature_pair(arrays, index, device="cuda"):
    result = []
    for view in range(2):
        n = int(arrays["counts"][index, view])
        # Copy outside inference_mode: trainable layers must save these tensors.
        result.append(
            {
                "keypoints": torch.tensor(
                    np.asarray(arrays["keypoints"][index, view, :n]).copy(),
                    device=device,
                )[None],
                "descriptors": torch.tensor(
                    np.asarray(arrays["descriptors"][index, view, :n]).copy(),
                    device=device,
                    dtype=torch.float32,
                )[None],
                "image_size": torch.tensor([[512.0, 512.0]], device=device),
            }
        )
    m0 = torch.tensor(
        np.asarray(
            arrays["matches"][index, 0, : int(arrays["counts"][index, 0])]
        ).copy(),
        device=device,
        dtype=torch.long,
    )[None]
    m1 = torch.tensor(
        np.asarray(
            arrays["matches"][index, 1, : int(arrays["counts"][index, 1])]
        ).copy(),
        device=device,
        dtype=torch.long,
    )[None]
    return result[0], result[1], m0, m1
