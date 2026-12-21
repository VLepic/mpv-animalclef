"""A symmetric pair classifier over frozen SuperPoint tokens and coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cross_view import sha256

WIDTH = 64
HEADS = 4
DEPTH = 2
DROPOUT = 0.1


def swap_images(values):
    left, right = values.chunk(2)
    return torch.cat((right, left))


class PairBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_norm = nn.LayerNorm(WIDTH)
        self.cross_norm = nn.LayerNorm(WIDTH)
        self.self_attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH * 2),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH * 2, WIDTH),
        )
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens, padding):
        normalized = self.self_norm(tokens)
        within, _ = self.self_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=padding,
            need_weights=False,
        )
        tokens = tokens + self.dropout(within)
        normalized = self.cross_norm(tokens)
        other = swap_images(normalized)
        across, _ = self.cross_attention(
            normalized,
            other,
            other,
            key_padding_mask=swap_images(padding),
            need_weights=False,
        )
        tokens = tokens + self.dropout(across)
        return tokens + self.dropout(self.feed_forward(tokens))


class SpotPairTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(256 + 2, WIDTH), nn.LayerNorm(WIDTH))
        self.blocks = nn.ModuleList(PairBlock() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.score = nn.Sequential(
            nn.Linear(4 * WIDTH, WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, 1),
        )

    def forward(self, descriptors, positions, padding):
        # The batch contains the left images first, then the right images.
        tokens = self.embed(torch.cat((descriptors.float(), positions), dim=-1))
        for block in self.blocks:
            tokens = block(tokens, padding)
        tokens = self.norm(tokens)
        valid = ~padding.unsqueeze(-1)
        pooled_mean = tokens.masked_fill(~valid, 0).sum(1) / valid.sum(1)
        pooled_max = tokens.masked_fill(~valid, -torch.inf).amax(1)
        left, right = torch.cat((pooled_mean, pooled_max), dim=-1).chunk(2)
        summary = torch.cat(((left + right) / 2, (left - right).abs()), dim=-1)
        return self.score(summary).squeeze(-1).float()


class SpotTokens:
    def __init__(self, device, descriptors, keypoints, sizes, counts):
        self.device = torch.device(device)
        self.descriptors = torch.from_numpy(descriptors).to(self.device)
        coords = (keypoints - sizes[:, None] / 2) / (
            sizes.max(axis=1)[:, None, None] / 2
        )
        self.positions = torch.from_numpy(coords).to(self.device)
        self.padding = torch.from_numpy(
            np.arange(descriptors.shape[1])[None] >= counts[:, None],
        ).to(self.device)

    def logits(self, model, pairs):
        ordered = torch.as_tensor(pairs.T.copy().ravel(), device=self.device)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            return model(
                self.descriptors[ordered],
                self.positions[ordered],
                self.padding[ordered],
            )


def load_spot_tokens(rows, source, device):
    metrics = json.loads((source / "metrics.json").read_text())
    method = metrics["model_provenance"]["D_spots_local"]
    directory = source / "local_features" / Path(method["features"]["root"]).name
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["status"] != "complete"
        or manifest["signature"] != method["matching"]["config"]["features"]
    ):
        raise ValueError("The SuperPoint cache must match the original local method D")
    ids = manifest["config"]["image_ids"]
    index = {image_id: offset for offset, image_id in enumerate(ids)}
    if len(index) != len(ids) or not rows.split.eq("train").all():
        raise ValueError(
            "The local experiment requires unique caches and labeled images"
        )
    indexes = [index[image_id] for image_id in rows.image_id]
    filenames = ("descriptors", "keypoints", "sizes", "counts")
    paths = [directory / f"{name}.npy" for name in filenames]
    descriptors, keypoints, sizes, counts = [
        np.load(path, mmap_mode="r", allow_pickle=False)[indexes] for path in paths
    ]
    expected = (len(rows), manifest["config"]["keypoints"])
    if (
        descriptors.shape != (*expected, 256)
        or keypoints.shape != (*expected, 2)
        or sizes.shape != (len(rows), 2)
        or counts.shape != (len(rows),)
        or not np.isfinite(descriptors).all()
        or not np.isfinite(keypoints).all()
        or not np.isfinite(sizes).all()
        or np.any(sizes <= 0)
        or np.any(counts < 1)
        or np.any(counts > expected[1])
    ):
        raise ValueError("Invalid SuperPoint descriptors, positions, or padding")
    return SpotTokens(device, descriptors, keypoints, sizes, counts), {
        "signature": manifest["signature"],
        "source": manifest["config"],
        "cache_sha256": {
            name: sha256(path) for name, path in zip(filenames, paths, strict=True)
        },
        "max_points": expected[1],
    }
