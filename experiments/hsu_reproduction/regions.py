"""Stage E salamander normalization and gallery-trained pair verification."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import normalize as l2

from experiments.hsu_reproduction.data import OUTPUT, atomic_npz, load_image, square
from experiments.hsu_reproduction.features import Miew, normalize
from experiments.hsu_reproduction.stage_a import index_pairs, join, neighbor_mask

REGION_SIZE = 384
REGION_POINTS = 384


def regions(photo):
    photo.thumbnail((640, 640), Image.Resampling.LANCZOS)
    rgb = np.array(photo)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = (
        (hsv[..., 0] >= 15)
        & (hsv[..., 0] <= 40)
        & (hsv[..., 1] >= 90)
        & (hsv[..., 2] >= 90)
    )
    dark = hsv[..., 2] <= 92
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    connected = cv2.morphologyEx(
        (yellow | dark).astype(np.uint8), cv2.MORPH_CLOSE, kernel
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    yellow_counts = np.bincount(labels[yellow], minlength=len(stats))
    yellow_counts[0] = 0
    if len(stats) < 2 or yellow_counts.max() == 0:
        fallback = np.array(square(photo, REGION_SIZE))
        return fallback, fallback
    component = yellow_counts.argmax()
    mask = labels == component
    x, y, width, height = stats[component, :4]
    crop = rgb[y : y + height, x : x + width].copy()
    crop_mask = mask[y : y + height, x : x + width]
    crop[~crop_mask] = 0
    body = np.array(square(Image.fromarray(crop), REGION_SIZE))
    ys, xs = np.where(crop_mask)
    xy = np.column_stack([xs, ys]).astype(np.float32)
    _, axes, values = cv2.PCACompute2(xy, mean=None)
    if len(values) > 1 and values[0, 0] >= 2 * values[1, 0]:
        angle = np.degrees(np.arctan2(axes[0, 1], axes[0, 0]))
        transform = cv2.getRotationMatrix2D(
            (REGION_SIZE / 2, REGION_SIZE / 2), float(angle), 1
        )
        body = cv2.warpAffine(body, transform, (REGION_SIZE, REGION_SIZE))
    _, _, patch_stats, centers = cv2.connectedComponentsWithStats(
        (yellow & mask).astype(np.uint8)
    )
    cx, cy = centers[1 + np.argmax(patch_stats[1:, cv2.CC_STAT_AREA])]
    extent = max(20, round(max(width, height) * 0.24))
    head = rgb[
        max(0, int(cy) - extent) : int(cy) + extent,
        max(0, int(cx) - extent) : int(cx) + extent,
    ].copy()
    head_mask = mask[
        max(0, int(cy) - extent) : int(cy) + extent,
        max(0, int(cx) - extent) : int(cx) + extent,
    ]
    head[~head_mask] = 0
    return body, np.array(square(Image.fromarray(head), REGION_SIZE))


def region_features(rows, split):
    path = OUTPUT / "regions" / f"salamander_{split}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["image_ids"].tolist() != rows.image_id.tolist():
                raise ValueError(f"Changed Stage E photo order for {split}")
            return {name: data[name] for name in data.files if name != "image_ids"}
    count = len(rows)
    model = Miew().cuda().eval()
    sift = cv2.SIFT_create(nfeatures=REGION_POINTS)
    vectors = []
    points = np.zeros((count, 2, REGION_POINTS, 2), dtype=np.float32)
    descriptors = np.zeros((count, 2, REGION_POINTS, 128), dtype=np.float32)
    counts = np.zeros((count, 2), dtype=np.int32)
    batch = []
    for i, row in enumerate(rows.itertuples(index=False)):
        imgs = regions(load_image(row.path))
        batch.extend(imgs)
        for j, rgb in enumerate(imgs):
            k, d = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
            if d is not None:
                n = min(len(k), REGION_POINTS)
                points[i, j, :n] = np.array([p.pt for p in k[:n]])
                descriptors[i, j, :n] = d[:n]
                counts[i, j] = n
        if len(batch) >= 32 or i + 1 == count:
            array = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                vectors.append(l2(model(normalize(array)).float()).cpu().numpy())
            batch.clear()
    features = {
        "vectors": np.concatenate(vectors).reshape(count, 2, -1),
        "points": points,
        "descriptors": descriptors,
        "counts": counts,
    }
    atomic_npz(path, image_ids=np.asarray(rows.image_id, dtype=str), **features)
    print(f"REGIONS {split} {count}", flush=True)
    return features


def measurements(raw_sim, data, pairs):
    result = np.empty((len(pairs), 5), dtype=np.float32)
    vectors = data["vectors"]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for index, (i, j) in enumerate(pairs):
        sim = (vectors[i] * vectors[j]).sum(axis=1)
        inliers = np.zeros(2, dtype=np.float32)
        for region in range(2):
            a, b = data["counts"][[i, j], region]
            if min(a, b) < 4:
                continue
            values = data["descriptors"]
            matches = matcher.knnMatch(
                values[i, region, :a], values[j, region, :b], k=2
            )
            kept = [
                first
                for first, second in matches
                if first.distance < 0.75 * second.distance
            ]
            if len(kept) >= 4:
                p = data["points"]
                x = p[i, region, [match.queryIdx for match in kept]]
                y = p[j, region, [match.trainIdx for match in kept]]
                _, mask = cv2.estimateAffinePartial2D(
                    x, y, method=cv2.RANSAC, ransacReprojThreshold=3
                )
                if mask is not None:
                    inliers[region] = mask.sum()
        result[index] = [raw_sim[i, j], *sim, *inliers]
    return result


def candidate_mask(raw, features, views):
    same = (views[:, None] == views) & np.isin(views[:, None], ("top", "right"))
    candidates = np.zeros_like(raw, dtype=bool)
    for sim in (
        raw,
        features[:, 0] @ features[:, 0].T,
        features[:, 1] @ features[:, 1].T,
    ):
        top = neighbor_mask(np.where(same, sim, -np.inf), 12)
        candidates |= top | top.T
    return same & candidates


def fit_region_rule(rows, raw, data):
    ids = rows.identity.to_numpy()
    views = rows.orientation.to_numpy()
    true = ids[:, None] == ids
    same_view = (views[:, None] == views) & np.isin(views[:, None], ("top", "right"))
    pairs = index_pairs(
        (candidate_mask(raw, data["vectors"], views) | true) & same_view
    )
    truth = true[pairs[:, 0], pairs[:, 1]]
    rng = np.random.default_rng(2026)
    indices = np.flatnonzero(~truth)
    sampled = rng.choice(indices, min(2400, len(indices)), replace=False)
    selected = np.sort(np.r_[np.flatnonzero(truth), sampled])
    features = measurements(raw, data, pairs[selected])
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(
        features, truth[selected]
    )


def stage_e(rows, labels, raw, data, classifier):
    views = rows.orientation.to_numpy()
    body = data["vectors"][:, 0]
    appearance = ((views[:, None] == "top") & (raw >= 0.75)) | (
        (views[:, None] == "right") & (body @ body.T >= 0.60)
    )
    pairs = index_pairs(
        candidate_mask(raw, data["vectors"], views)
        & (labels[:, None] != labels)
        & appearance
    )
    if not len(pairs):
        return labels
    values = measurements(raw, data, pairs)
    probability = classifier.predict_proba(values)[:, 1]
    raw_sim, body_sim, _, body_n, head_n = values.T
    strongest = np.maximum(body_n, head_n)
    qualifying = probability >= 0.90
    qualifying &= (
        (views[pairs[:, 0]] == "top") & (strongest >= 10) & (raw_sim >= 0.75)
    ) | ((views[pairs[:, 0]] == "right") & (strongest >= 15) & (body_sim >= 0.60))
    proposals = [
        (int(i), int(j), float(p))
        for (i, j), p in zip(pairs[qualifying], probability[qualifying], strict=True)
    ]
    return join(labels, proposals, cap=12, gain=16)
