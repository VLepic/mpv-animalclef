"""Evaluate spot evidence on fixed same-view pairs and separate identity folds."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score

from experiments.hsu_reproduction.data import LYNX, SALAMANDER, SEED
from experiments.spot_segmentation.pilot import ABLATION, HERE, LONG_EDGE
from baseline.features import write_json
from salamander.local import PaddedLightGlue, extract_local

RGB_ARCHIVE = ABLATION / "local_features/C_sam_local-62cc236104e2"
D_ARCHIVE = ABLATION / "local_features/D_spots_local-c56d646f5f6b"
D_SCORES = ABLATION / "pair_scores/D_spots_local-b0d90c1089f3"
FEATURE_NAMES = ("descriptors", "keypoints", "counts", "sizes")
MIN_MATCH_CONFIDENCE = 0.20


def archive_rows(directory, rows):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete features in {directory}")
    index = pd.Index(manifest["config"]["image_ids"])
    positions = index.get_indexer(rows.image_id)
    if (positions < 0).any() or not index.is_unique:
        raise ValueError(f"Feature IDs absent or duplicated in {directory}")
    return manifest, positions


def input_features(kind, rows, destination):
    if kind == SALAMANDER:
        _, ind = archive_rows(RGB_ARCHIVE, rows)
        features = {
            key: np.load(RGB_ARCHIVE / f"{key}.npy", mmap_mode="r")[ind]
            for key in FEATURE_NAMES
        }
        processed = Path(
            json.loads((ABLATION / "segmentation_manifest.json").read_text())["root"]
        )
        qc = pd.read_csv(ABLATION / "mask_qc.csv", dtype={"image_id": str}).set_index(
            "image_id"
        )
        sizes = []
        for path in qc.loc[rows.image_id, "rgb_path"]:
            with Image.open(processed / path) as crop:
                sizes.append(crop.size)
        if not np.array_equal(features["sizes"], sizes):
            raise ValueError(
                "Archived RGB feature coordinates do not agree with crop sizes"
            )
        return features
    source = destination / "annotation_inputs"
    files = [f"{ident}.png" for ident in rows.annotation_id]
    fingerprint = hashlib.sha256()
    for name in files:
        fingerprint.update((source / name).read_bytes())
    arrays, _ = extract_local(
        rows, source, files, destination, "lynx_rgb", fingerprint.hexdigest()
    )
    return arrays


def archived_d(rows, pairs):
    manifest, indices = archive_rows(D_ARCHIVE, rows)
    config = json.loads((D_SCORES / "manifest.json").read_text())
    if (
        config["status"] != "complete"
        or config["config"]["features"] != manifest["signature"]
    ):
        raise ValueError("Mismatched scores from method D")
    scores = np.load(D_SCORES / "scores.npy", mmap_mode="r")[
        indices[pairs.left], indices[pairs.right]
    ]
    if not np.isfinite(scores).all():
        raise ValueError("Archived D scores missing a pilot pair")
    return scores


def polygons(array, edits, value):
    for points in edits:
        cv2.fillPoly(array, [np.asarray(points, dtype=np.int32)], value)


def correction(ident, source, records, destination):
    original = np.asarray(Image.open(source / f"{ident}_spots.png"))
    body = np.asarray(Image.open(source / f"{ident}_body.png")) > 0
    mask = original.copy()
    edit = records.get(ident, {})
    ignored = np.zeros_like(mask)
    if edit.get("accept_candidate"):
        candidate = np.asarray(
            Image.open(destination / "mask_review" / f"{ident}_candidate.png")
        )
        allowed = (
            np.full_like(mask, 255) if "allow" not in edit else np.zeros_like(mask)
        )
        polygons(allowed, edit.get("allow", []), 255)
        polygons(allowed, edit.get("reject", []), 0)
        mask = np.maximum(mask, candidate & allowed)
    polygons(mask, edit.get("add", []), 255)
    polygons(mask, edit.get("remove", []), 0)
    polygons(ignored, edit.get("ignore", []), 255)
    mask[~body] = 0
    folder = destination / "corrected_masks"
    folder.mkdir(exist_ok=True)
    Image.fromarray(mask).save(folder / f"{ident}.png")
    Image.fromarray(ignored).save(folder / f"{ident}_ignored.png")
    return original, mask, ignored, int((mask != original).sum())


def spot_map(mask, coordinates):
    n, labels = cv2.connectedComponents((mask > 0).astype("uint8"))
    x, y = coordinates.T
    closest = np.full(len(coordinates), -1)
    weight = np.zeros(len(coordinates))
    # Nearest labeled pixel at up to four pixels on the annotation image.
    for dx, dy in sorted(
        ((a, b) for a in range(-4, 5) for b in range(-4, 5)),
        key=lambda ab: ab[0] ** 2 + ab[1] ** 2,
    ):
        distance = np.hypot(dx, dy)
        if distance > 4:
            continue
        col = np.rint(x).astype(int) + dx
        row = np.rint(y).astype(int) + dy
        label = labels[
            np.clip(row, 0, labels.shape[0] - 1), np.clip(col, 0, labels.shape[1] - 1)
        ]
        keep = (closest < 0) & (label > 0)
        closest[keep] = label[keep]
        weight[keep] = 1 - 0.15 * distance
    return closest, weight, n - 1


def geometric_inliers(left, right):
    if len(left) < 3:
        return np.zeros(len(left), dtype=bool)
    transform, mask = cv2.estimateAffinePartial2D(
        left,
        right,
        method=cv2.RANSAC,
        ransacReprojThreshold=5,
        maxIters=2000,
        confidence=0.99,
    )
    if transform is None:
        return np.zeros(len(left), dtype=bool)
    scale = np.linalg.norm(transform[:, 0])
    if not 0.40 <= scale <= 2.5:
        return np.zeros(len(left), dtype=bool)
    return mask.ravel().astype(bool)


def weighted_score(weights, a, b):
    """Use at most one contribution from each spot or grid cell on either image."""
    used_a, used_b, selected = set(), set(), []
    for i in np.argsort(-weights, kind="stable"):
        if weights[i] <= 0:
            break
        if a[i] >= 0 and b[i] >= 0 and a[i] not in used_a and b[i] not in used_b:
            selected.append(i)
            used_a.add(a[i])
            used_b.add(b[i])
    if len(selected) < 2:
        return 0.0, len(selected)
    return float(weights[selected].sum()), len(selected)


def grid_cells(points):
    cells = (points / 32).astype(int)
    return 64 * cells[:, 1] + cells[:, 0]


def rgb_geometry(arrays, pairs):
    engine = PaddedLightGlue(arrays, amp=False, flash=False)
    indices = pairs[["left", "right"]].to_numpy()
    check = engine.verify_against_upstream(indices[:4], fp32_tolerance=1e-4)
    for i in range(0, len(indices), 16):
        batch = indices[i : i + 16]
        values, correspondences = engine.probabilities(batch[:, 0], batch[:, 1])
        for (a, b), confidence, target in zip(
            batch, values.cpu().numpy(), correspondences.cpu().numpy()
        ):
            source = np.flatnonzero(confidence >= MIN_MATCH_CONFIDENCE)
            t = target[source]
            p = arrays["keypoints"][a, source] * (1024 / max(arrays["sizes"][a]))
            q = arrays["keypoints"][b, t] * (1024 / max(arrays["sizes"][b]))
            keep = geometric_inliers(p, q)
            yield (
                a,
                b,
                source[keep],
                t[keep],
                p[keep],
                q[keep],
                confidence[source[keep]],
                check,
            )


def best_threshold(pairs, score):
    left = pairs[pairs.fold.eq("selection")]
    truth = left.same_identity.to_numpy()
    budget = int((~truth).sum()) // 100
    values = left[score].to_numpy()
    best = (0, 0, float("inf"))
    for threshold in sorted(set(values[values > 0])):
        predicts = values >= threshold
        fp, tp = int((predicts & ~truth).sum()), int((predicts & truth).sum())
        if fp <= budget:
            best = max(best, (tp, -fp, float(threshold)))
    return best[2]


def measure(pairs, score, threshold):
    y = pairs.same_identity.to_numpy()
    x = pairs[score].to_numpy()
    hit = x >= threshold
    tp = pairs[hit & y]
    return {
        "pairs": len(y),
        "positives": int(y.sum()),
        "negatives": int((~y).sum()),
        "tp": len(tp),
        "fp": int((hit & ~y).sum()),
        "fn": int((~hit & y).sum()),
        "ap": float(average_precision_score(y, x)) if y.any() else None,
        "nonzero_scores": int(np.count_nonzero(x)),
        "positive_identities": sorted(tp.identity.unique().tolist()),
    }


def edge_samples(destination, rows, pairs, geometry):
    source = destination / "annotation_inputs"
    examples = pairs[pairs.fold.eq("evaluation")].sort_values(
        "rgb_geometry", ascending=False
    )
    for prefix, rule in (
        ("same", examples.same_identity),
        ("different", ~examples.same_identity),
    ):
        for n, (idx, record) in enumerate(examples.loc[rule].head(3).iterrows(), 1):
            a, b = [
                Image.open(source / f"{rows.annotation_id.iloc[i]}.png").convert("RGB")
                for i in (record.left, record.right)
            ]
            pair = Image.new(
                "RGB", (a.width + b.width, max(a.height, b.height) + 25), (12, 12, 12)
            )
            pair.paste(a, (0, 25))
            pair.paste(b, (a.width, 25))
            draw = ImageDraw.Draw(pair)
            draw.text(
                (6, 5),
                f"RGB RANSAC   {record.left_id} / {record.right_id}",
                fill="white",
            )
            for p, q in geometry[idx]:
                draw.line(
                    [
                        tuple(p * LONG_EDGE / 1024 + [0, 25]),
                        tuple(q * LONG_EDGE / 1024 + [a.width, 25]),
                    ],
                    fill=(80, 225, 255),
                )
            pair.save(destination / f"example_{prefix}_{n}.png")


def run(kind):
    cv2.setRNGSeed(SEED)
    torch.set_num_threads(4)
    destination = HERE / "runs" / kind
    rows = pd.read_csv(
        destination / "splits.csv", dtype={"image_id": str, "annotation_id": str}
    )
    pairs = pd.read_csv(
        destination / "pairs.csv", dtype={"left_id": str, "right_id": str}
    )
    if not (
        np.array_equal(rows.image_id.to_numpy()[pairs.left], pairs.left_id)
        and np.array_equal(rows.image_id.to_numpy()[pairs.right], pairs.right_id)
    ):
        raise ValueError("Pair indices differ from annotation split")
    pairs["identity"] = rows.identity.to_numpy()[pairs.left]
    annotated = HERE / f"{kind}_annotations.json"
    records = json.loads(annotated.read_text())
    if set(records) != set(rows.annotation_id):
        raise ValueError("Every pilot photo needs a recorded annotation decision")
    arrays = input_features(kind, rows, destination)
    source = destination / "annotation_inputs"
    evidence, metadata = [], []
    if kind == SALAMANDER:
        pairs["archived_d"] = archived_d(rows, pairs)
        checked_views = set()
        for i, ident in enumerate(rows.annotation_id):
            original, corrected, ignore, changed = correction(
                ident, source, records, destination
            )
            size = arrays["sizes"][i]
            actual_size = np.asarray(Image.open(source / f"{ident}.png").size)
            kpts = (
                arrays["keypoints"][i, : arrays["counts"][i]] + 0.5
            ) * actual_size / size - 0.5
            indices = np.rint(kpts).astype(int)
            reading = (
                ignore[
                    indices[:, 1].clip(0, ignore.shape[0] - 1),
                    indices[:, 0].clip(0, ignore.shape[1] - 1),
                ]
                == 0
            )
            masks = {}
            for name, mask in (
                ("otsu_weighted", original),
                ("corrected_weighted", corrected),
            ):
                labels, weights, _ = spot_map(mask, kpts)
                masks[name] = (labels, weights * reading)
            evidence.append(masks)
            view = rows.orientation[i]
            if view not in checked_views:
                rgb = np.asarray(
                    Image.open(source / f"{ident}.png").convert("RGB")
                ).copy()
                rgb[(corrected > 0) & (original == 0)] = (0, 195, 190)
                overlay = Image.fromarray(rgb)
                draw = ImageDraw.Draw(overlay)
                for (x, y), weight in zip(
                    kpts, masks["corrected_weighted"][1], strict=True
                ):
                    draw.ellipse(
                        (x - 1, y - 1, x + 1, y + 1),
                        outline="white" if weight > 0 else "#df4279",
                    )
                overlay.save(destination / f"coordinate_check_{view}.png")
                checked_views.add(view)
            metadata.append(
                {
                    "annotation_id": ident,
                    "annotation_source": "agent_reviewed_color_proposal"
                    if changed
                    else "LAB/Otsu_inherited",
                    "changed_pixels": changed,
                    "ignored_pixels": int(np.count_nonzero(ignore)),
                }
            )
    else:
        from experiments.spot_segmentation.lynx import manual_features, point_scores

        evidence, metadata = manual_features(rows, source, arrays, records)

    frame_geometry = []
    for n, (a, b, left, right, p, q, confidence, verified) in enumerate(
        rgb_geometry(arrays, pairs)
    ):
        value, support = weighted_score(confidence, grid_cells(p), grid_cells(q))
        result = {
            "rgb_geometry": value,
            "rgb_inliers": len(confidence),
            "rgb_regions": support,
        }
        if kind == SALAMANDER:
            for name in ("otsu_weighted", "corrected_weighted"):
                u, v = evidence[a][name], evidence[b][name]
                w = confidence * np.minimum(u[1][left], v[1][right])
                result[name], result[name + "_regions"] = weighted_score(
                    w, u[0][left], v[0][right]
                )
        else:
            result.update(
                point_scores(evidence[a], evidence[b], left, right, confidence)
            )
        frame_geometry.append(list(zip(p, q)))
        for key, val in result.items():
            pairs.loc[n, key] = val
    for col in (
        "rgb_inliers",
        "rgb_regions",
        "otsu_weighted_regions",
        "corrected_weighted_regions",
    ):
        if col in pairs:
            pairs[col] = pairs[col].astype(int)
    variants = (
        ["rgb_geometry", "archived_d", "otsu_weighted", "corrected_weighted"]
        if kind == SALAMANDER
        else ["rgb_geometry", "rgb_reviewed_regions", "spots_sift", "spots_weighted"]
    )
    report = {}
    for score in variants:
        evaluation = pairs[pairs.fold.eq("evaluation")]
        if kind == LYNX:
            # All methods compare the same pairs containing two annotated photos.
            pairs_valid = pairs[pairs.annotations_available.eq(1)]
            evaluation = pairs_valid[pairs_valid.fold.eq("evaluation")]
        else:
            pairs_valid = pairs
        threshold = best_threshold(pairs_valid, score)
        report[score] = {
            "threshold": threshold if np.isfinite(threshold) else None,
            "selection": measure(
                pairs_valid[pairs_valid.fold.eq("selection")], score, threshold
            ),
            "evaluation": measure(evaluation, score, threshold),
            "by_view": {
                k: measure(p, score, threshold) for k, p in evaluation.groupby("view")
            },
        }
    edge_samples(destination, rows, pairs, frame_geometry)
    pd.DataFrame(metadata).to_csv(destination / "annotation_manifest.csv", index=False)
    pairs.to_csv(destination / "pair_scores.csv", index=False)
    write_json(
        destination / "metrics.json",
        {"variants": report, "matcher_verification": verified},
    )
    for key, value in report.items():
        print(
            key,
            {k: value["evaluation"][k] for k in ("tp", "fp", "fn", "ap")},
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=("salamander", "lynx"))
    run({"salamander": SALAMANDER, "lynx": LYNX}[parser.parse_args().species])


if __name__ == "__main__":
    main()
