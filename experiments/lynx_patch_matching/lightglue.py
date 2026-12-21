"""Measure cluster merges using a complete HSU LightGlue control for both splits."""

import hashlib
import json
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from lightglue import LightGlue
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction import local
from experiments.hsu_reproduction.data import LYNX, OUTPUT
from experiments.lynx_patch_matching.run import DEST, merge, pair_metrics
from salamander.local import PaddedLightGlue


def fill_counts(rows, pairs, role, *, kind=LYNX, cache_dir=DEST / "hsu_cache"):
    a, b = pairs.i.to_numpy() - rows.idx.min(), pairs.j.to_numpy() - rows.idx.min()
    if role in {"holdout", "test"}:
        archive = OUTPUT / "sift" / kind / f"{role}_512.npz"
        arrays = np.load(archive)
        assert arrays["image_ids"].tolist() == rows.image_id.tolist()
        tag = hashlib.sha256(",".join(rows.image_id).encode()).hexdigest()[:12]
        cache = np.load(OUTPUT / "counts" / kind / f"{role}_512_{tag}.npz")
        counts = cache["counts"][a, b].copy()
    else:
        with patch.object(local, "OUTPUT", cache_dir):
            arrays = local.sift_arrays(kind, "tune", rows, 512)
        counts = np.full(len(pairs), -1)
    missing = np.flatnonzero(counts < 0)
    net = LightGlue(
        features="sift", depth_confidence=-1, width_confidence=-1, flash=True, mp=False
    )
    engine = PaddedLightGlue(arrays, model=net)
    for start in range(0, len(missing), 32):
        idx = missing[start : start + 32]
        conf, _ = engine.probabilities(a[idx], b[idx])
        counts[idx] = (conf > 0.5).sum(1).cpu().numpy()
    return counts


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frame = pd.read_csv(DEST / "scores.csv")
    rows = pd.read_csv(DEST / "images.csv", dtype={"image_id": str})
    for role in ("tune", "holdout"):
        group = rows[rows.role == role]
        pairs = frame[frame.role == role]
        frame.loc[pairs.index, "lg"] = fill_counts(group, pairs, role)
    assert frame.lg.ge(0).all()
    frame.to_csv(DEST / "scores_lightglue.csv", index=False)
    pred = pd.read_csv(DEST / "partitions.csv", dtype={"image_id": str})
    baseline, truth = pred.baseline.to_numpy(), pred.identity.to_numpy()
    report = {}
    for method in ("lg", "rootsift", "hardnet_6", "hardnet_10", "lynx_6", "lynx_10"):
        key = "lightglue" if method == "lg" else f"lightglue_plus_{method}"
        frame[key] = np.log1p(frame.lg)
        if method != "lg":
            frame[key] += 0.25 * np.log1p(frame[method])
        threshold = np.nextafter(
            frame.loc[(frame.role == "tune") & ~frame.same, key].max(), np.inf
        )
        h = frame[frame.role == "holdout"].copy()
        h[["i", "j"]] -= rows.loc[rows.role == "holdout", "idx"].min()
        labels = merge(baseline, h, key, threshold)
        pred[key] = labels
        added = np.triu(
            (labels[:, None] == labels) & (baseline[:, None] != baseline), k=1
        )
        correct = truth[:, None] == truth
        report[key] = pair_metrics(h, key, int((~h.same).sum() * 0.01))
        report[key].update(
            ari=adjusted_rand_score(truth, labels),
            added_tp=int((added & correct).sum()),
            added_fp=int((added & ~correct).sum()),
            threshold=threshold,
        )
    pred.to_csv(DEST / "partitions.csv", index=False)
    (DEST / "lightglue_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
