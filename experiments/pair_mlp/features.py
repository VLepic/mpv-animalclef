"""Build identity-disjoint candidate pairs and symmetric features for experiment 40."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER, TURTLE, splits
from experiments.lynx_patch_matching.lightglue import fill_counts
from experiments.lynx_patch_matching.run import (
    SCALES,
    correspondences,
    coverage,
    describe,
)
from experiments.salamander_turtle_patches.run import RUN as PREVIOUS
from experiments.salamander_turtle_patches.run import SEG, get_inputs, shortlist

RUN = Path(__file__).resolve().parent / "run"
SEED = 40


def partitions(kind):
    parts = splits()[2][kind]
    hold = parts["holdout"]
    gallery = parts["gallery"]
    available = gallery[~gallery.identity.isin(hold.identity)]
    prior = pd.read_csv(
        PREVIOUS / kind / "tune_images.csv",
        dtype={"image_id": str},
        keep_default_na=False,
    )
    rng = np.random.default_rng(SEED)
    if kind == TURTLE:
        tune = prior
        extra = available[~available.identity.isin(tune.identity)]
        selected = []
        for identity in rng.permutation(extra.identity.unique()):
            group = extra.index[extra.identity == identity]
            selected.extend(
                rng.choice(
                    group, min(12, len(group), 768 - len(selected)), replace=False
                )
            )
            if len(selected) == 768:
                break
        train = extra.loc[sorted(selected)]
    else:
        # Stratify identity counts so both development parts have repeated individuals.
        counts = available.groupby("identity").size()
        train_ids = []
        for _, group in counts.groupby(counts):
            shuffled = rng.permutation(group.index)
            train_ids.extend(shuffled[np.arange(len(group)) % 3 != 2])
        train = available[available.identity.isin(train_ids)]
        tune = available[~available.identity.isin(train_ids)]
    frames = {"train": train, "tune": tune, "holdout": hold}
    for role, rows in frames.items():
        assert all(
            set(rows.identity).isdisjoint(other.identity)
            for name, other in frames.items()
            if name != role
        )
    return {
        k: r.reset_index(drop=True).assign(idx=lambda t: t.index)
        for k, r in frames.items()
    }


def embeddings(kind, role, rows, model):
    source = role if role in ("holdout", "test") else "gallery"
    with np.load(OUTPUT / "embeddings" / kind / f"{source}_{model}.npz") as f:
        indices = pd.Index(f["image_ids"]).get_indexer(rows.image_id)
        assert np.all(indices >= 0)
        vec = f["vectors"][indices]
    return vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-8)


def local_signals(features, vectors, i, j):
    if i not in vectors or j not in vectors:
        return 0, 0, 0
    x, y = features[i][0], features[j][0]
    a, b = correspondences(vectors[i], vectors[j], x, y, 0.85)
    if len(a) < 3:
        return 0, 0, 0
    spread = min(cv2.contourArea(cv2.convexHull(z)) for z in (x[a], y[b])) / 512**2
    return coverage(x[a], y[b]), len(a), spread


def build(kind, role, rows, model, records):
    dest = RUN / kind / role
    dest.mkdir(exist_ok=True, parents=True)
    rows[["image_id", "identity"]].to_csv(dest / "images.csv", index=False)
    source = role if role in ("holdout", "test") else "tune"
    top, _ = shortlist(kind, source, rows, use_orientation=kind != TURTLE)
    i, j = np.where(np.triu(top, 1))
    ids = rows.image_id.to_numpy()
    pairs = pd.DataFrame(
        {
            "i": i,
            "j": j,
            "image_a": ids[i],
            "image_b": ids[j],
        }
    )
    if role != "test":
        truth = rows.identity.to_numpy()
        pairs["same"] = truth[i] == truth[j]
    for name in ("miew_ft", "dino"):
        vec = embeddings(kind, role, rows, name)
        pairs[name] = np.einsum("ij,ij->i", vec[i], vec[j])
    features, _ = get_inputs(kind, rows, records)
    for index, scale in enumerate(SCALES):
        vectors = describe(model, features, rows, index)
        pairs[[f"patch{scale}", f"inliers{scale}", f"hull{scale}"]] = [
            local_signals(features, vectors, a, b) for a, b in zip(i, j)
        ]
    del features, vectors
    # Reuse the exact cached calibration images where available.
    cache = (
        PREVIOUS / "hsu_cache"
        if kind == TURTLE and role == "tune"
        else dest / "hsu_cache"
    )
    pairs["lg"] = fill_counts(rows, pairs, source, kind=kind, cache_dir=cache)
    pairs.to_csv(dest / "features.csv", index=False)
    print(kind, role, len(rows), len(pairs), flush=True)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    torch.set_num_threads(1)
    model = HardNet().cuda().eval()
    for kind in (TURTLE, SALAMANDER):
        records = {
            r["image_id"]: r
            for r in json.loads((SEG[kind] / "records.json").read_text())
        }
        for role, rows in partitions(kind).items():
            build(kind, role, rows, model, records)


if __name__ == "__main__":
    main()
