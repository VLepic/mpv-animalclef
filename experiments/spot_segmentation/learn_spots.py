"""Train gallery-only contrastive embeddings for single spots and small spot motifs."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.hsu_reproduction.data import SEED
from experiments.spot_segmentation.gallery_cascade import (
    ABLATION,
    blend_weights,
    evaluate,
    masks,
    scale_negative_scores,
)
from experiments.spot_segmentation.gallery_cascade import (
    OUT as CASCADE,
)
from experiments.spot_segmentation.patches import (
    SIDE,
    average_top_three,
    correspondences,
    few_patches,
    single_patches,
)
from experiments.spot_segmentation.pilot import HERE
from baseline.features import write_json

OUT = HERE / "runs" / "learned_spots"
EPOCHS = 12
STEPS = 50
BATCH = 96


class SpotEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 24, 5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
        )

    def forward(self, images):
        return F.normalize(self.features(images), dim=1)


def gallery_correspondences(gallery_rows, patches):
    mined = []
    for _, subset in gallery_rows.groupby(["identity", "orientation"]):
        for left, right in combinations(subset.index, 2):
            a, b = patches[left], patches[right]
            matches = [item for item in correspondences(a, b) if item[0] >= 0.68]
            if len(matches) < 5:
                continue
            x = np.asarray([a.points[i] for _, i, _, _, _ in matches], dtype=np.float32)
            y = np.asarray([b.points[j] for _, _, j, _, _ in matches], dtype=np.float32)
            tf, result = cv2.estimateAffinePartial2D(
                x, y, method=cv2.RANSAC, ransacReprojThreshold=4, confidence=0.99
            )
            if tf is None or result.sum() < 5 or result.mean() < 0.5:
                continue
            if not 0.4 <= np.linalg.norm(tf[:, 0]) <= 2.5:
                continue
            for (_, i, j, variant_a, variant_b), ok in zip(
                matches, result.ravel(), strict=True
            ):
                if ok:
                    mined.append((left, i, variant_a, right, j, variant_b))
    return mined


def image_tensor(vector, channels):
    images = vector.reshape(len(vector), channels, SIDE, SIDE)
    # Descriptors are L2-normalized and nonnegative. Restore unit peak per channel.
    images = images / np.maximum(images.max(axis=(-1, -2), keepdims=True), 1e-6)
    return torch.from_numpy(images).to("cuda")


def augment(images):
    n = len(images)
    angles = (torch.rand(n, device=images.device) - 0.5) * 0.6
    scale = 0.88 + 0.24 * torch.rand(n, device=images.device)
    c, s = scale * angles.cos(), scale * angles.sin()
    shift = (torch.rand((n, 2), device=images.device) - 0.5) * 0.24
    matrices = torch.stack((c, -s, shift[:, 0], s, c, shift[:, 1]), dim=1).reshape(
        n, 2, 3
    )
    grid = F.affine_grid(matrices, images.shape, align_corners=False)
    changed = F.grid_sample(images, grid, align_corners=False)
    # Simulate small contour changes and holes from LAB/Otsu around spot boundaries.
    expanded = F.max_pool2d(changed, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-changed, 3, stride=1, padding=1)
    amounts = (torch.rand((n, 1, 1, 1), device=images.device) - 0.5) * 0.9
    blended = changed + amounts.clamp_min(0) * (expanded - changed)
    blended += (-amounts).clamp_min(0) * (eroded - changed)
    return (blended + torch.randn_like(blended) * 0.025).clamp(0, 1)


def gallery_samples(patches, gallery, mined, channels):
    vectors, examples, cross_image = [], defaultdict(list), defaultdict(list)
    index = {}
    for row in gallery.itertuples():
        p = patches[row.Index]
        for i, feature in enumerate(p.descriptors):
            for variant, values in enumerate(feature):
                if not p.members[i][variant]:
                    continue
                index[row.Index, i, variant] = len(vectors)
                examples[row.identity].append(len(vectors))
                vectors.append(values)
    for left, a, va, right, b, vb in mined:
        identity = gallery.loc[left, "identity"]
        if identity != gallery.loc[right, "identity"]:
            raise ValueError("Invalid inter-photo training positive")
        if channels == 1:
            va = vb = 0
        pair = index[left, a, va], index[right, b, vb]
        cross_image[identity].append(pair)
    return image_tensor(np.asarray(vectors), channels), examples, cross_image


def fit(patches, gallery, mined, channels):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tensors, examples, cross_image = gallery_samples(patches, gallery, mined, channels)
    seen = sorted(examples)
    if len(seen) < BATCH:
        raise ValueError("Not enough gallery identities with usable patches")
    model = SpotEncoder(channels).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    labels = torch.arange(BATCH, device="cuda")
    history, n_real = [], 0
    for epoch in range(EPOCHS):
        value = torch.zeros((), device="cuda")
        for _ in range(STEPS):
            pairs = []
            for identity in rng.choice(seen, size=BATCH, replace=False):
                if cross_image[identity] and rng.random() < 0.65:
                    pool = cross_image[identity]
                    a, b = pool[rng.integers(len(pool))]
                    n_real += 1
                else:
                    a = b = rng.choice(examples[identity])
                pairs.append((a, b))
            left, right = np.asarray(pairs).T
            first = model(augment(tensors[left]))
            second = model(augment(tensors[right]))
            similarity = first @ second.T / 0.09
            loss = (
                F.cross_entropy(similarity, labels) / 2
                + F.cross_entropy(similarity.T, labels) / 2
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            value += loss.detach()
        history.append(float(value / STEPS))
        print(
            f"channels {channels} epoch {epoch + 1}: loss {history[-1]:.4f}", flush=True
        )
    return model.eval(), {
        "gallery_identities": len(seen),
        "templates": len(tensors),
        "mined_positive_draws": n_real,
        "total_positive_draws": STEPS * EPOCHS * BATCH,
        "loss_by_epoch": history,
    }


@torch.inference_mode()
def encode(model, patches, channels):
    items = [(i, p) for i, p in patches.items() if len(p.descriptors)]
    values = np.concatenate(
        [p.descriptors.reshape(-1, channels * SIDE**2) for _, p in items]
    )
    # Batchwise transfer keeps the spot tensors bounded even on the larger gallery.
    encoded = np.concatenate(
        [
            model(image_tensor(values[lo : lo + 1024], channels)).cpu().numpy()
            for lo in range(0, len(values), 1024)
        ]
    )
    result = patches.copy()
    offset = 0
    for i, p in items:
        length = int(np.prod(p.descriptors.shape[:2]))
        features = encoded[offset : offset + length].reshape(
            *p.descriptors.shape[:2], 64
        )
        has_template = np.asarray(
            [[bool(members) for members in options] for options in p.members]
        )
        result[i] = replace(p, descriptors=features * has_template[..., None])
        offset += length
    return result


def score_candidates(frame, patches):
    return [
        average_top_three(correspondences(patches[p.query], patches[p.candidate]))
        for p in frame.itertuples()
    ]


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(
        CASCADE / "candidate_scores.csv", dtype={"query_id": str, "gallery_id": str}
    )
    routes = pd.read_csv(CASCADE / "queries.csv")
    data = pd.read_csv(ABLATION / "input_rows.csv", dtype=str).fillna("")
    gallery = data[data.role.eq("gallery")]
    if not (
        data.loc[frame["query"], "image_id"].tolist() == frame.query_id.tolist()
        and data.loc[frame["candidate"], "image_id"].tolist()
        == frame.gallery_id.tolist()
        and set(frame["candidate"]).issubset(gallery.index)
        and set(frame["query"]).isdisjoint(gallery.index)
    ):
        raise ValueError("Training / query split or gallery lookup changed")
    active = np.union1d(gallery.index, frame["query"])
    source = dict(zip(active, masks(data.loc[active]), strict=True))
    few = {i: few_patches(s) for i, s in source.items()}
    del source
    mined = gallery_correspondences(gallery, few)
    mined_image_pairs = {(p[0], p[3]) for p in mined}
    print(
        f"MINED {len(mined)} correspondences, {len(mined_image_pairs)} pairs",
        flush=True,
    )
    pd.DataFrame(
        mined, columns=["left", "spot_a", "variant_a", "right", "spot_b", "variant_b"]
    ).to_csv(OUT / "gallery_positive_pairs.csv", index=False)
    report = {
        "training": {},
        "inferred_correspondences": len(mined),
        "gallery_photos_with_mined_positives": len(
            {p[pos] for p in mined for pos in (0, 3)}
        ),
        "gallery_image_pairs_with_mined_positives": len(mined_image_pairs),
        "evaluation": {},
    }
    for name, channels in (("few", 2), ("single", 1)):
        if channels == 2:
            patches = few
        else:
            del few
            spots = masks(data.loc[active])
            patches = {i: single_patches(s) for i, s in zip(active, spots, strict=True)}
            del spots
            frame["raw_single"] = score_candidates(frame, patches)
        model, stats = fit(patches, gallery, mined, channels)
        torch.save(model.state_dict(), OUT / f"{name}.pt")
        report["training"][name] = stats
        vectors = encode(model, patches, channels)
        field = f"learned_{name}"
        frame[field] = score_candidates(frame, vectors)
        del vectors, patches, model
    for field in ("learned_few", "raw_single", "learned_single"):
        fused = f"d_and_{field}"
        for _, group in frame.groupby("view"):
            frame.loc[group.index, f"scaled_{field}"] = scale_negative_scores(
                group, field
            )
        frame[fused], weights = blend_weights(
            frame, "scaled_method_d", f"scaled_{field}", by_view=True
        )
        for score in (field, fused):
            metrics, thresholds, winners = evaluate(frame, routes, score)
            report["evaluation"][score] = {
                "holdout": metrics,
                "rejection_thresholds": thresholds,
            }
            if score == fused:
                report["evaluation"][score]["weights"] = weights
            winners.to_csv(OUT / f"winners_{score}.csv", index=False)
            print(score, metrics["all"], flush=True)
    frame[
        [
            "query_id",
            "gallery_id",
            "role",
            "view",
            "truth",
            "patch",
            "learned_few",
            "raw_single",
            "learned_single",
        ]
    ].to_csv(OUT / "scores.csv", index=False)
    write_json(OUT / "metrics.json", report)


if __name__ == "__main__":
    main()
