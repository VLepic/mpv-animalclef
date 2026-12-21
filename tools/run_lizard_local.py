"""Compare zero-shot local-feature scores for TexasHornedLizards."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.evaluation import cluster_rejected, make_submission
from baseline.features import FeatureConfig, cache_signature, read_metadata, write_json
from lynx_experiments.common import DATA_ROOT
from lynx_experiments.local import CONFIDENCE, KEYPOINTS, extract, file_hash, verify
from salamander.local import LIGHTGLUE_COMMIT, PaddedLightGlue

DATASET = "TexasHornedLizards"
OUTPUT = ROOT / "outputs/lizard_local"
BASELINE = ROOT / "outputs/lynx_wildfusion/submission.csv"
GEOMETRY = {
    "model": "partial_affine",
    "min_fit_matches": 8,
    "long_edge_px": 512,
    "max_error_px": 3.5,
    "min_inlier_fraction": 0.50,
    "min_hull_fraction": 0.018,
    "scale_range": [0.50, 2.00],
    "max_iterations": 1000,
}
THRESHOLDS = (8, 10, 12, 14, 16, 20)
PRIMARY_THRESHOLD = 12


def within_body(arrays, masks):
    filtered = {name: np.copy(array) for name, array in arrays.items()}
    for i, path in enumerate(masks):
        with Image.open(path) as image:
            mask = np.asarray(image) > 0
        height, width = mask.shape
        if (width, height) != tuple(arrays["sizes"][i]):
            raise ValueError(f"Body mask and features differ for {path}")
        n = arrays["counts"][i]
        x, y = np.rint(arrays["keypoints"][i, :n]).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        selected = np.flatnonzero(inside)
        selected = selected[mask[y[selected], x[selected]]]
        filtered["counts"][i] = len(selected)
        for name in ["keypoints", "descriptors"]:
            filtered[name][i] = 0
            filtered[name][i, : len(selected)] = arrays[name][i, selected]
    return filtered


def geometry(points_left, points_right, sizes):
    """Fit scale/rotation/translation in resized units and verify in both views."""
    empty = np.zeros(len(points_left), dtype=bool)
    if len(points_left) < GEOMETRY["min_fit_matches"]:
        return empty, 0.0, None
    factors = np.float32(GEOMETRY["long_edge_px"]) / sizes.max(axis=1, keepdims=True)
    left = np.asarray(points_left * factors[0], dtype="float32")
    right = np.asarray(points_right * factors[1], dtype="float32")
    error = GEOMETRY["max_error_px"]
    matrix, _ = cv2.estimateAffinePartial2D(
        left,
        right,
        method=cv2.RANSAC,
        ransacReprojThreshold=error,
        maxIters=GEOMETRY["max_iterations"],
        confidence=0.995,
    )
    if matrix is None:
        return empty, 0.0, None
    scale = np.hypot(*matrix[0, :2])
    lo, hi = GEOMETRY["scale_range"]
    if not lo <= scale <= hi:
        return empty, 0.0, None
    errors = np.linalg.norm(left @ matrix[:, :2].T + matrix[:, 2] - right, axis=1)
    consistent = errors <= error * min(1, scale)
    sizes_scaled = sizes * factors
    hull_fraction = (
        min(
            cv2.contourArea(cv2.convexHull(points[consistent])) / float(np.prod(size))
            for points, size in zip((left, right), sizes_scaled)
        )
        if consistent.sum() >= 3
        else 0.0
    )
    return consistent, hull_fraction, matrix


def point_matches(engine, pairs):
    probabilities, indices = engine.probabilities(pairs[:, 0], pairs[:, 1])
    batch, src = torch.where(probabilities >= CONFIDENCE)
    dst = indices[batch, src]
    return np.column_stack((batch.cpu().numpy(), src.cpu().numpy(), dst.cpu().numpy()))


def score_view(rows, pairs, view, crops, source_hash):
    paths = [crops / view / f"{image_id}.png" for image_id in rows.image_id]
    masks = [crops / "body_mask" / f"{image_id}.png" for image_id in rows.image_id]
    config = {
        "view": view,
        "image_ids": rows.image_id.tolist(),
        "crop_source_sha256": source_hash,
        "view_sha256": [file_hash(p) for p in paths],
        "mask_sha256": [file_hash(p) for p in masks] if view == "body" else [],
        "code_commit": LIGHTGLUE_COMMIT,
        "weights": {
            name: file_hash(Path(torch.hub.get_dir()) / "checkpoints" / name)
            for name in ("aliked-n16.pth", "aliked_lightglue_v0-1_arxiv.pth")
        },
        "keypoints": KEYPOINTS,
        "long_edge_px": 512,
        "confidence": CONFIDENCE,
        "geometry": GEOMETRY,
        "precision": "FP32, flash disabled",
        "opencv": cv2.__version__,
        "torch": torch.__version__,
    }
    folder = OUTPUT / view
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Cached configuration changed for {view}")
    write_json(config_path, config)
    destination = folder / "pair_scores.npz"
    if not destination.exists():
        arrays, _ = extract(
            rows, paths, folder, config["crop_source_sha256"], include_test=True
        )
        if view == "body":
            arrays = within_body(arrays, masks)
        features = {
            "min": int(arrays["counts"].min()),
            "median": float(np.median(arrays["counts"])),
            "max": int(arrays["counts"].max()),
            "empty": int((arrays["counts"] == 0).sum()),
        }
        rng = np.random.default_rng(2026)
        chosen = pairs[rng.choice(len(pairs), size=3, replace=False)]
        comparisons, _ = verify(arrays, chosen)
        from lightglue import LightGlue

        model = LightGlue(
            features="aliked",
            depth_confidence=-1,
            width_confidence=-1,
            mp=False,
            flash=False,
        )
        engine = PaddedLightGlue(arrays, model=model, amp=False, flash=False)
        raw = np.zeros(len(pairs), dtype="uint16")
        inlier_count = np.zeros_like(raw)
        coverage = np.zeros(len(pairs), dtype="float32")
        started = time.monotonic()
        for offset in range(0, len(pairs), 32):
            chunk = pairs[offset : offset + 32]
            matches = point_matches(engine, chunk)
            boundaries = np.searchsorted(matches[:, 0], np.arange(len(chunk) + 1))
            for i, (left, right) in enumerate(chunk):
                records = matches[boundaries[i] : boundaries[i + 1]]
                index = offset + i
                raw[index] = len(records)
                if len(records) >= GEOMETRY["min_fit_matches"]:
                    points_left = arrays["keypoints"][left, records[:, 1]]
                    points_right = arrays["keypoints"][right, records[:, 2]]
                    inliers, fraction, _ = geometry(
                        points_left, points_right, arrays["sizes"][[left, right]]
                    )
                    inlier_count[index] = inliers.sum()
                    coverage[index] = fraction
            done = offset + len(chunk)
            if done % 3200 == 0 or done == len(pairs):
                print(
                    f"LIZARD_PAIRS {view} {done}/{len(pairs)} {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        fraction = inlier_count / raw.clip(1)
        verified = np.where(
            (fraction >= GEOMETRY["min_inlier_fraction"])
            & (coverage >= GEOMETRY["min_hull_fraction"]),
            inlier_count,
            0,
        )
        tmp = destination.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            pairs=pairs,
            raw=raw,
            inliers=inlier_count,
            coverage=coverage,
            verified=verified,
        )
        write_json(
            folder / "features.json",
            {
                **features,
                "native_comparisons": comparisons,
                "wall_time_scoring_seconds": time.monotonic() - started,
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()
                / (1024 * 1024),
            },
        )
        os.replace(tmp, destination)
        del engine, model
        torch.cuda.empty_cache()
    with np.load(destination) as saved:
        if not np.array_equal(saved["pairs"], pairs):
            raise ValueError(f"Pair cache order differs for {view}")
        return {
            name: saved[name] for name in ("raw", "inliers", "coverage", "verified")
        }


def quantify(labels):
    sizes = pd.Series(labels).value_counts().to_numpy(dtype=int)
    return {
        "clusters": len(sizes),
        "singletons": int((sizes == 1).sum()),
        "largest_cluster": int(sizes.max()),
        "largest_five": sizes[:5].tolist(),
        "same_cluster_pairs": int(np.sum(sizes * (sizes - 1) // 2)),
    }


def merge_export(metadata, sample, previous, rows, groups):
    replacement = pd.Series(
        [f"cluster_{DATASET}_local_{label}" for label in groups],
        index=rows.image_id,
    )
    result = previous.copy()
    lizards = result.image_id.isin(rows.image_id)
    result.loc[lizards, "cluster"] = result.loc[lizards, "image_id"].map(replacement)
    result = make_submission(metadata, sample, result)
    if not result.loc[~lizards, :].equals(previous.loc[~lizards, :]):
        raise ValueError("Predictions for other animals differ")
    return result


def run():
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    metadata, sample = read_metadata(DATA_ROOT)
    rows = metadata[metadata.dataset.eq(DATASET)].copy().reset_index(drop=True)
    if (
        len(rows) != 274
        or not rows.split.eq("test").all()
        or rows.identity.ne("").any()
    ):
        raise ValueError("Unexpected lizard rows")
    baseline_hash = file_hash(BASELINE)
    if (
        baseline_hash
        != "03747555723f92e1d25f98b6ef99e6f94ea1d93c62b60e08e47c543f7ab35d2d"
    ):
        raise ValueError("Source CSV differs from submission 58482708")
    previous = pd.read_csv(BASELINE, dtype="string").fillna("")
    old_labels = (
        previous.set_index("image_id").loc[rows.image_id, "cluster"].to_numpy(dtype=str)
    )
    signature = cache_signature(metadata, FeatureConfig())
    cache = ROOT / "outputs/baseline/cache" / signature[:20]
    cached_ids = pd.read_csv(cache / "rows.csv", dtype="string").image_id
    if not cached_ids.equals(metadata.image_id):
        raise ValueError("MegaDescriptor cache ordering differs")
    vectors = np.load(cache / "embeddings.npy", mmap_mode="r")[
        metadata.dataset.eq(DATASET).to_numpy()
    ]
    threshold = 0.35
    baseline_groups = cluster_rejected(vectors, threshold)

    l, r = np.triu_indices(len(rows), 1)
    pairs = np.column_stack((l, r))
    baseline_joined = old_labels[l] == old_labels[r]
    if not np.array_equal(baseline_joined, baseline_groups[l] == baseline_groups[r]):
        raise ValueError("MegaDescriptor control must match the published partition")
    crops = OUTPUT / "crops"
    crop_manifest = crops / "manifest.json"
    crop_rows = json.loads(crop_manifest.read_text())
    if set(crop_rows) != set(rows.image_id):
        raise ValueError("Run prepare_lizard_crops.py for the full set first")
    hashes = {
        "crop_manifest": file_hash(crop_manifest),
        "crop_config": file_hash(crops / "config.json"),
    }
    start = time.monotonic()
    pair_data = {
        "left": rows.image_id.to_numpy()[l],
        "right": rows.image_id.to_numpy()[r],
        "baseline_cosine": 1 - pdist(vectors.astype("float64"), metric="cosine"),
        "baseline_joined": baseline_joined,
    }
    comparisons = [
        {
            "variant": "MegaDescriptor",
            "linkage": "average",
            "threshold": threshold,
            **quantify(old_labels),
            "agreement_ari_with_baseline": 1.0,
            "new_pairs_vs_baseline": 0,
            "removed_pairs_vs_baseline": 0,
        }
    ]
    candidates = None
    for view in ("center", "body"):
        torch.cuda.reset_peak_memory_stats()
        scores = score_view(rows, pairs, view, crops, hashes["crop_manifest"])
        for name, values in scores.items():
            pair_data[f"{view}_{name}"] = values
        for kind in ("raw", "verified"):
            score = scores[kind].astype("float64")
            for method in ("average", "complete"):
                tree = linkage(KEYPOINTS - score, method=method)
                for minimum in THRESHOLDS:
                    labels = fcluster(tree, t=KEYPOINTS - minimum, criterion="distance")
                    joined = labels[l] == labels[r]
                    if method == "complete" and np.any(joined & (score < minimum)):
                        raise AssertionError(
                            "Complete-link cluster contains an unsupported pair"
                        )
                    comparisons.append(
                        {
                            "variant": f"{view}_{kind}",
                            "linkage": method,
                            "threshold": minimum,
                            **quantify(labels),
                            "agreement_ari_with_baseline": adjusted_rand_score(
                                old_labels, labels
                            ),
                            "new_pairs_vs_baseline": int(
                                (joined & ~baseline_joined).sum()
                            ),
                            "removed_pairs_vs_baseline": int(
                                (~joined & baseline_joined).sum()
                            ),
                        }
                    )
                    if (
                        kind == "verified"
                        and method == "complete"
                        and minimum == PRIMARY_THRESHOLD
                    ):
                        pair_data[f"{view}_cluster_joined"] = joined
                        if view == "body":
                            candidates = labels

    output = OUTPUT / "submission_candidate.csv"
    result = merge_export(metadata, sample, previous, rows, candidates)
    tmp = output.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    if not pd.read_csv(tmp, dtype="string").equals(result.astype("string")):
        raise ValueError("Candidate CSV failed round-trip")
    if file_hash(BASELINE) != baseline_hash:
        raise ValueError("Baseline submission changed")
    os.replace(tmp, output)
    pd.DataFrame(pair_data).to_csv(OUTPUT / "pair_scores.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUTPUT / "comparison.csv", index=False)
    write_json(
        OUTPUT / "summary.json",
        {
            "images": len(rows),
            "pairs": len(pairs),
            "crops_sam": sum(rec["status"] == "sam_mask" for rec in crop_rows.values()),
            "geometry": GEOMETRY,
            "crop_hashes": hashes,
            "baseline": comparisons[0],
            "candidate": next(
                row
                for row in comparisons
                if row["variant"] == "body_verified"
                and row["linkage"] == "complete"
                and row["threshold"] == PRIMARY_THRESHOLD
            ),
            "candidate_sha256": file_hash(output),
            "baseline_sha256": baseline_hash,
            "non_lizard_rows_preserved": len(result) - len(rows),
            "wall_time_seconds": time.monotonic() - start,
            "ari": None,
        },
    )


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
