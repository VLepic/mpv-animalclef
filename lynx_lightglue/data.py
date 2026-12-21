"""Deterministic homography pairs from frozen gallery images, with true matches."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from baseline.features import write_json

from .core import Config, parameter_digest, payload


def project(points, homography):
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ homography.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def points_visible(points, mask):
    valid = np.isfinite(points).all(axis=1)
    inside = (
        valid
        & (points[:, 0] >= 0)
        & (points[:, 0] < mask.shape[1])
        & (points[:, 1] >= 0)
        & (points[:, 1] < mask.shape[0])
    )
    result = np.zeros(len(points), dtype=bool)
    locations = np.floor(points[inside]).astype(int)
    result[inside] = mask[locations[:, 1], locations[:, 0]]
    return result


def ground_truth(
    points0, points1, homography, mask0, mask1, positive=3.0, negative=6.0
):
    """Symmetric reprojection distance, mutual NN, positive/unmatched/ignore labels."""
    m0 = np.full(len(points0), -2, dtype="int16")
    m1 = np.full(len(points1), -2, dtype="int16")
    if not len(points0) or not len(points1):
        return m0, m1
    forward, backward = (
        project(points0, homography),
        project(points1, np.linalg.inv(homography)),
    )
    foreground0, foreground1 = (
        points_visible(points0, mask0),
        points_visible(points1, mask1),
    )
    visible0 = foreground0 & points_visible(forward, mask1)
    visible1 = foreground1 & points_visible(backward, mask0)
    distance0 = ((forward[:, None] - points1[None]) ** 2).sum(axis=2)
    distance1 = ((points0[:, None] - backward[None]) ** 2).sum(axis=2)
    distance = np.maximum(distance0, distance1)
    distance[~(visible0[:, None] & visible1[None])] = np.inf
    nn0, nn1 = distance.argmin(axis=1), distance.argmin(axis=0)
    rows = np.arange(len(points0))
    hits = (nn1[nn0] == rows) & (distance[rows, nn0] < positive**2)
    m0[rows[hits]] = nn0[hits]
    m1[nn0[hits]] = rows[hits]
    d0 = np.where(foreground1[None], distance0, np.inf).min(axis=1)
    d1 = np.where(foreground0[:, None], distance1, np.inf).min(axis=0)
    m0[foreground0 & ((d0 > negative**2) | ~visible0)] = -1
    m1[foreground1 & ((d1 > negative**2) | ~visible1)] = -1
    return m0, m1


def photometric(image, rng):
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.65, 1.35)))
    image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.75, 1.25)))
    if rng.random() < 0.25:
        image = ImageOps.grayscale(image).convert("RGB")
    if rng.random() < 0.3:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=int(rng.integers(60, 96)))
        with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
            image = decoded.convert("RGB")
    return image


def synthetic_pair(path, seed, config=Config(), *, foreground_path=None):
    rng = np.random.default_rng(seed)
    size = config.canvas_size
    with Image.open(path) as raw:
        source = ImageOps.contain(raw.convert("RGB"), (size - 32, size - 32))
    canvas = Image.new("RGB", (size, size))
    offset = ((size - source.width) // 2, (size - source.height) // 2)
    canvas.paste(source, offset)
    original = np.asarray(canvas)
    if foreground_path is None:
        mask = (original.max(axis=2) > 2).astype("uint8")
    else:
        with Image.open(foreground_path) as cutout:
            foreground = cutout.convert("RGB").resize(
                source.size, Image.Resampling.NEAREST
            )
        mask_canvas = Image.new("RGB", canvas.size)
        mask_canvas.paste(foreground, offset)
        mask = (np.asarray(mask_canvas).max(axis=2) > 2).astype("uint8")
    mask = cv2.erode(
        mask,
        np.ones((config.foreground_erosion, config.foreground_erosion), dtype="uint8"),
    )
    corners = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype="float32"
    )
    affine = cv2.getRotationMatrix2D(
        (size / 2, size / 2),
        float(rng.uniform(-15, 15)),
        float(rng.uniform(0.85, 1.15)),
    )
    affine[:, 2] += rng.uniform(-0.06, 0.06, size=2) * size
    homography = np.eye(3)
    homography[:2] = affine
    moved = (
        project(corners, homography).astype("float32")
        + rng.uniform(-0.035, 0.035, (4, 2)).astype("float32") * size
    )
    homography = cv2.getPerspectiveTransform(corners, moved).astype("float64")
    warped = cv2.warpPerspective(
        original, homography, (size, size), flags=cv2.INTER_LINEAR, borderValue=0
    )
    mask1 = cv2.warpPerspective(
        mask, homography, (size, size), flags=cv2.INTER_NEAREST, borderValue=0
    )
    if rng.random() < 0.25:
        width, height = rng.integers(30, 100, size=2)
        x, y = int(rng.integers(0, size - width)), int(rng.integers(0, size - height))
        warped[y : y + height, x : x + width] = 0
        mask1[y : y + height, x : x + width] = 0
    first, second = photometric(canvas, rng), photometric(Image.fromarray(warped), rng)
    return first, second, homography, mask.astype(bool), mask1.astype(bool)


def sampled_rows(data, epoch, config=Config()):
    gallery = data[data.role.eq("gallery")]
    if gallery.empty or not gallery.split.eq("train").all():
        raise ValueError("Synthetic training requires the original train gallery")
    groups = [g.index.to_numpy() for _, g in gallery.groupby("identity", sort=True)]
    rng = np.random.default_rng(config.seed + epoch)
    labels = np.arange(config.pairs_per_epoch) % len(groups)
    rng.shuffle(labels)
    return np.array([rng.choice(groups[i]) for i in labels], dtype="int32")


def prepare_epoch(
    data,
    paths,
    output,
    epoch,
    source_signature,
    config=Config(),
    *,
    features="aliked",
    foreground_paths=None,
):
    import torch
    from lightglue import ALIKED, SuperPoint

    source_rows = sampled_rows(data, epoch, config)
    configuration = {
        "config": payload(config),
        "epoch": epoch,
        "source": source_signature,
        "source_image_ids": data.loc[source_rows, "image_id"].tolist(),
    }
    if features != "aliked" or foreground_paths is not None:
        configuration.update(
            extractor=features, separate_body_mask=foreground_paths is not None
        )
    signature = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    folder = Path(output) / "training_pairs" / f"epoch{epoch:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if (
        manifest_path.exists()
        and json.loads(manifest_path.read_text())["signature"] != signature
    ):
        raise ValueError("Synthetic training cache configuration differs")
    progress = folder / "progress.json"
    start = json.loads(progress.read_text())["completed"] if progress.exists() else 0
    n, k = config.pairs_per_epoch, config.max_keypoints
    extractor_class, dimension = {
        "aliked": (ALIKED, 128),
        "superpoint": (SuperPoint, 256),
    }[features]
    shapes = {
        "descriptors": ((n, 2, k, dimension), "float16"),
        "keypoints": ((n, 2, k, 2), "float32"),
        "counts": ((n, 2), "int32"),
        "matches": ((n, 2, k), "int16"),
        "positives": ((n,), "int32"),
        "source_rows": ((n,), "int32"),
    }
    arrays = {
        name: np.lib.format.open_memmap(
            folder / f"{name}.npy",
            mode="r+" if (folder / f"{name}.npy").exists() else "w+",
            dtype=dtype,
            shape=shape,
        )
        for name, (shape, dtype) in shapes.items()
    }
    arrays["source_rows"][:] = source_rows
    if start == n and manifest_path.exists():
        return arrays, json.loads(manifest_path.read_text())
    extractor = extractor_class(max_num_keypoints=k).eval().cuda().requires_grad_(False)
    frozen_before = parameter_digest(extractor)
    examples_path = folder / "examples.json"
    examples = json.loads(examples_path.read_text()) if examples_path.exists() else []
    for cursor in range(start, n):
        index = int(source_rows[cursor])
        seed = config.seed + epoch * 100000 + cursor * 7
        for attempt in range(3):
            images = synthetic_pair(
                paths[index],
                seed + attempt,
                config,
                foreground_path=foreground_paths[index]
                if foreground_paths is not None
                else None,
            )
            first, second, H, mask0, mask1 = images
            pair_features = []
            for image in [first, second]:
                tensor = (
                    torch.from_numpy(np.asarray(image).copy())
                    .permute(2, 0, 1)
                    .float()
                    .cuda()
                    / 255
                )
                with torch.inference_mode():
                    feature = extractor.extract(tensor, resize=None)
                pair_features.append(
                    {
                        name: value[0].cpu().numpy()
                        for name, value in feature.items()
                        if name in ["keypoints", "descriptors"]
                    }
                )
            labels = ground_truth(
                pair_features[0]["keypoints"],
                pair_features[1]["keypoints"],
                H,
                mask0,
                mask1,
                config.positive_pixels,
                config.negative_pixels,
            )
            positives = int((labels[0] >= 0).sum())
            if positives >= config.minimum_positive_matches:
                break
        for view in range(2):
            count = len(pair_features[view]["keypoints"])
            arrays["counts"][cursor, view] = count
            arrays["descriptors"][cursor, view] = 0
            arrays["keypoints"][cursor, view] = 0
            arrays["matches"][cursor, view] = -2
            arrays["descriptors"][cursor, view, :count] = pair_features[view][
                "descriptors"
            ]
            arrays["keypoints"][cursor, view, :count] = pair_features[view]["keypoints"]
            arrays["matches"][cursor, view, :count] = labels[view]
        arrays["positives"][cursor] = positives
        if epoch == 1 and cursor < 6:
            first.save(folder / f"example{cursor}_view0.png")
            second.save(folder / f"example{cursor}_view1.png")
            examples.append(
                {
                    "pair": cursor,
                    "image_id": str(data.loc[index, "image_id"]),
                    "homography": H.tolist(),
                    "positive_matches": positives,
                }
            )
            write_json(examples_path, examples)
        if (cursor + 1) % 32 == 0 or cursor + 1 == n:
            for array in arrays.values():
                array.flush()
            write_json(progress, {"signature": signature, "completed": cursor + 1})
            write_json(
                Path(output) / "status.json",
                {
                    "stage": "synthetic_pairs",
                    "epoch": epoch,
                    "completed": cursor + 1,
                    "total": n,
                },
            )
            print("LG_SYNTHETIC_PAIRS", epoch, cursor + 1, n, flush=True)
    frozen_after = parameter_digest(extractor)
    if frozen_before != frozen_after or any(
        p.requires_grad or p.grad is not None for p in extractor.parameters()
    ):
        raise AssertionError("Frozen feature extractor changed or received gradients")
    manifest = {
        "signature": signature,
        "config": configuration,
        "pairs": n,
        "gallery_only": True,
        f"{features}_frozen_digest": frozen_before,
        f"{features}_frozen_unchanged": True,
        f"{features}_has_gradients": False,
        "valid_training_pairs": int(
            (arrays["positives"] >= config.minimum_positive_matches).sum()
        ),
        "mean_positive_matches": float(arrays["positives"].mean()),
        "examples": examples,
        "folder": str(folder),
    }
    write_json(manifest_path, manifest)
    del extractor
    torch.cuda.empty_cache()
    return arrays, manifest
