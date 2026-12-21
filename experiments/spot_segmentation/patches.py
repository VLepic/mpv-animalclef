"""Score one-spot and multi-spot crops on the earlier fixed same-view pilot."""

import argparse
import json
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.hsu_reproduction.data import LYNX, SALAMANDER, SEED
from experiments.spot_segmentation.matching import (
    best_threshold,
    geometric_inliers,
    measure,
)
from experiments.spot_segmentation.pilot import HERE, LONG_EDGE
from baseline.features import write_json

SIDE = 32
CENTER = (SIDE - 1) / 2
GRID_X, GRID_Y = np.meshgrid(np.arange(SIDE), np.arange(SIDE))


@dataclass
class Spots:
    image: np.ndarray
    points: np.ndarray
    labels: np.ndarray | None
    radii: np.ndarray
    component_ids: np.ndarray


@dataclass
class Patches:
    points: np.ndarray
    descriptors: np.ndarray
    members: list[list[frozenset]]
    transforms: np.ndarray


def mask_spots(image, mask):
    _, labels, stats, points = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA]
    indices = np.flatnonzero((area >= 8) & (area <= 0.08 * mask.size))
    indices = indices[indices != 0]
    indices = indices[np.argsort(-area[indices], kind="stable")[:64]]
    return Spots(
        image, points[indices], labels, np.sqrt(area[indices] / np.pi), indices
    )


def load_spots(kind, run, ident, manual):
    source = run / "annotation_inputs"
    rgb = np.asarray(Image.open(source / f"{ident}.png").convert("RGB"))
    if kind == SALAMANDER:
        mask = np.asarray(Image.open(source / f"{ident}_spots.png")) > 0
        return mask_spots(rgb, mask)
    points = np.asarray(manual[ident], dtype=float).reshape(-1, 2)
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    distances[distances < 1e-6] = np.inf
    if len(points):
        radii = np.clip(distances.min(axis=1) * 0.55, 4, 9)
    else:
        radii = np.empty(0, dtype=float)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return Spots(gray, points, None, radii, np.arange(len(points)))


def inverse_crop(center, step, degrees):
    radians = np.deg2rad(degrees)
    c, s = np.cos(radians), np.sin(radians)
    rotation = step * np.array([[c, -s], [s, c]], dtype=np.float32)
    offset = center - rotation @ np.array([CENTER, CENTER])
    return np.column_stack((rotation, offset)).astype(np.float32)


def crop(source, transform):
    return cv2.warpAffine(
        source, transform, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def normalize(vector, *, center=False):
    vector = vector.astype(np.float32).ravel()
    if center:
        vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def single_patches(spots):
    descriptors, transforms = [], []
    members = []
    for i, (point, radius) in enumerate(zip(spots.points, spots.radii, strict=True)):
        whole = spots.labels is not None
        if whole:
            image = (spots.labels == spots.component_ids[i]).astype(np.float32)
            # Align the long axis of an isolated mask before checking both directions.
            y, x = np.nonzero(image)
            _, axes = np.linalg.eigh(np.cov(np.column_stack((x, y)).T))
            direction = np.rad2deg(np.arctan2(axes[1, -1], axes[0, -1]))
        else:
            image = spots.image
            direction = 0
        settings = [
            inverse_crop(point, 5 * radius / SIDE, direction + angle)
            for angle in (0, 90, 180, 270)
        ]
        descriptors.append(
            [normalize(crop(image, tf), center=not whole) for tf in settings]
        )
        transforms.append(settings)
        members.append([frozenset((i,))] * len(settings))
    return bundle(spots, descriptors, transforms, members)


def bundle(spots, descriptors, transforms, members):
    length = len(descriptors)
    return Patches(
        spots.points[:length],
        np.asarray(descriptors, dtype=np.float32),
        members,
        np.asarray(transforms, dtype=np.float32),
    )


def few_patches(spots):
    points = spots.points
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    descriptors, transforms, members = [], [], []
    for i, point in enumerate(points):
        # Anchor the scale and direction to either of the two closest readable spots.
        # Use only the four closest neighbours as potential motif members.
        candidates = np.argsort(
            np.where(distances[i] >= 4, distances[i], np.inf), kind="stable"
        )[:4]
        candidates = candidates[
            (distances[i, candidates] >= 4) & (distances[i, candidates] <= 80)
        ]
        anchor_descriptor, anchor_tf, anchor_members = [], [], []
        for j in candidates[:2]:
            vector = points[j] - point
            angle = np.rad2deg(np.arctan2(vector[1], vector[0]))
            transform = inverse_crop(point, distances[i, j] / 9, angle)
            inverse = cv2.invertAffineTransform(transform)
            possible = np.r_[i, candidates]
            xy = points[possible] @ inverse[:, :2].T + inverse[:, 2]
            inside = ((xy >= 1) & (xy <= SIDE - 2)).all(axis=1)
            indices = possible[inside]
            if len(indices) < 3:
                continue
            pattern = np.zeros((SIDE, SIDE), np.float32)
            for x, y in xy[inside]:
                pattern += np.exp(
                    -((GRID_X - x) ** 2 + (GRID_Y - y) ** 2) / (2 * 1.15**2)
                )
            if spots.labels is not None:
                image = np.isin(spots.labels, spots.component_ids[indices]).astype(
                    np.float32
                )
            else:
                image = spots.image
            appearance = crop(image, transform)
            anchor_descriptor.append(
                np.concatenate(
                    [
                        normalize(pattern),
                        normalize(appearance, center=spots.labels is None),
                    ]
                )
                / np.sqrt(2)
            )
            anchor_tf.append(transform)
            anchor_members.append(frozenset(indices.tolist()))
        while len(anchor_descriptor) < 2:
            descriptor = (
                anchor_descriptor[0] if anchor_descriptor else np.zeros(2 * SIDE**2)
            )
            anchor_descriptor.append(descriptor)
            anchor_tf.append(anchor_tf[0] if anchor_tf else np.zeros((2, 3)))
            anchor_members.append(anchor_members[0] if anchor_members else frozenset())
        descriptors.append(anchor_descriptor)
        transforms.append(anchor_tf)
        members.append(anchor_members)
    return bundle(spots, descriptors, transforms, members)


def correspondences(a, b):
    if not len(a.descriptors) or not len(b.descriptors):
        return []
    n, av, f = a.descriptors.shape
    m, bv, _ = b.descriptors.shape
    raw = (a.descriptors.reshape(-1, f) @ b.descriptors.reshape(-1, f).T).reshape(
        n, av, m, bv
    )
    scores = raw.max(axis=(1, 3))
    best = scores.argmax(axis=1)
    reciprocal = scores.argmax(axis=0)
    result = []
    for i, j in enumerate(best):
        if reciprocal[j] != i or scores[i, j] <= 0:
            continue
        va, vb = np.unravel_index(raw[i, :, j, :].argmax(), (av, bv))
        result.append((float(scores[i, j]), i, j, va, vb))
    return sorted(result, reverse=True)


def average_top_three(matches):
    return sum(match[0] for match in matches[:3]) / 3


def geometrically_verified(a, b, matches):
    p = np.asarray([a.points[i] for _, i, _, _, _ in matches], np.float32)
    q = np.asarray([b.points[j] for _, _, j, _, _ in matches], np.float32)
    # These coordinates live on the 384 px crops. Use a 5 px tolerance on the
    # common 1024 px scale, as in the previous experiment.
    consistent = geometric_inliers(p * (1024 / LONG_EDGE), q * (1024 / LONG_EDGE))
    if consistent.sum() < 3:
        return 0.0
    independent, covered_a, covered_b = [], set(), set()
    for match, keep in zip(matches, consistent, strict=True):
        _, i, j, va, vb = match
        aa, bb = a.members[i][va], b.members[j][vb]
        if keep and not (aa & covered_a or bb & covered_b):
            independent.append(match)
            covered_a.update(aa)
            covered_b.update(bb)
    return average_top_three(independent) if len(independent) >= 2 else 0.0


def draw_pair(path, a: Spots, b: Spots, left: Patches, right: Patches, matches, label):
    if not matches:
        return
    score, i, j, va, vb = matches[0]
    pictures = []
    for spots, patches, anchor, version in ((a, left, i, va), (b, right, j, vb)):
        rgb = spots.image
        if rgb.ndim == 2:
            rgb = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        panel = Image.fromarray(rgb).convert("RGB")
        draw = ImageDraw.Draw(panel)
        for index in patches.members[anchor][version]:
            x, y = spots.points[index]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#37f4ff", width=2)
        tf = patches.transforms[anchor, version]
        corners = np.array([[0, 0], [SIDE - 1, 0], [SIDE - 1, SIDE - 1], [0, SIDE - 1]])
        points = corners @ tf[:, :2].T + tf[:, 2]
        draw.polygon([tuple(p) for p in points], outline="white")
        patch = crop(rgb, tf)
        thumbnail = Image.fromarray(patch).resize((128, 128), Image.Resampling.BILINEAR)
        pictures.append((panel, thumbnail))
    width = sum(p.width + 132 for p, _ in pictures)
    height = max(max(p.height, 128) for p, _ in pictures) + 22
    sheet = Image.new("RGB", (width, height), "#202020")
    x = 0
    for original, detail in pictures:
        sheet.paste(original, (x, 22))
        sheet.paste(detail, (x + original.width, 22))
        x += original.width + 132
    ImageDraw.Draw(sheet).text((4, 2), f"{label}    cosine={score:.3f}", fill="white")
    sheet.save(path)


def load_pairs(run, rows):
    pairs = pd.read_csv(
        run / "pair_scores.csv", dtype={"left_id": str, "right_id": str}
    )
    if not (
        np.array_equal(rows.image_id.to_numpy()[pairs.left], pairs.left_id)
        and np.array_equal(rows.image_id.to_numpy()[pairs.right], pairs.right_id)
    ):
        raise ValueError("Pilot pairs and image manifest are out of order")
    return pairs


def combine_with_spots_baseline(pairs):
    """Put method D and local-crop scores on a common scale using tuning negatives."""
    selection_negatives = pairs[pairs.fold.eq("selection") & ~pairs.same_identity]
    columns = ["archived_d", "few_spots"]
    scale = selection_negatives[columns].quantile(0.99, interpolation="higher")
    if (scale <= 0).any():
        raise ValueError("Degenerate score scale on the selection partition")
    return pairs[columns].div(scale).mean(axis=1), scale.to_dict()


def run(kind):
    cv2.setRNGSeed(SEED)
    cv2.setNumThreads(1)
    run = HERE / "runs" / kind
    destination = run / "patches"
    destination.mkdir(exist_ok=True)
    rows = pd.read_csv(
        run / "splits.csv", dtype={"image_id": str, "annotation_id": str}
    )
    data = pd.read_csv(run / "annotation_manifest.csv", dtype={"annotation_id": str})
    manual = (
        {r.annotation_id: json.loads(r.points) for r in data.itertuples()}
        if kind == LYNX
        else {}
    )
    sources = [load_spots(kind, run, ident, manual) for ident in rows.annotation_id]
    single = [single_patches(source) for source in sources]
    few = [few_patches(source) for source in sources]
    pairs = load_pairs(run, rows)
    if kind == LYNX:
        pairs = pairs[pairs.annotations_available.eq(1)].reset_index(drop=True)

    rows_to_draw = {}
    considered = []
    for p in pairs.itertuples():
        a, b = p.left, p.right
        isolated = correspondences(single[a], single[b])
        context = correspondences(few[a], few[b])
        single_score = average_top_three(isolated)
        few_score = average_top_three(context)
        verified = geometrically_verified(few[a], few[b], context)
        considered.append((single_score, few_score, verified))
        if p.fold == "evaluation" and context:
            label = "same_identity" if p.same_identity else "different_identity"
            if label not in rows_to_draw or few_score > rows_to_draw[label][0]:
                rows_to_draw[label] = (few_score, a, b, context)
    scores = ["single_spot", "few_spots", "verified_few_spots"]
    pairs[scores] = considered
    fusion_scale = None
    if kind == SALAMANDER:
        pairs["d_and_few_spots"], fusion_scale = combine_with_spots_baseline(pairs)
        scores.append("d_and_few_spots")
    baseline = (
        ["archived_d", "rgb_geometry"]
        if kind == SALAMANDER
        else ["cosine", "rgb_geometry"]
    )
    metrics = {}
    for name in baseline + scores:
        threshold = best_threshold(pairs, name)
        evaluated = pairs[pairs.fold.eq("evaluation")]
        metrics[name] = {
            "threshold": float(threshold) if np.isfinite(threshold) else None,
            "selection": measure(pairs[pairs.fold.eq("selection")], name, threshold),
            "evaluation": measure(evaluated, name, threshold),
            "by_view": {
                k: measure(g, name, threshold) for k, g in evaluated.groupby("view")
            },
        }
    for name, (_, a, b, matches) in rows_to_draw.items():
        draw_pair(
            destination / f"{name}.png",
            sources[a],
            sources[b],
            few[a],
            few[b],
            matches,
            f"{name.replace('_', ' ')}  {rows.image_id[a]} / {rows.image_id[b]}",
        )
    pairs.to_csv(destination / "scores.csv", index=False)
    write_json(
        destination / "metrics.json",
        {
            "species": kind,
            "images": len(rows),
            "images_with_spots": sum(bool(len(s.points)) for s in sources),
            "images_with_three_spot_patches": sum(
                any(block[0] for block in p.members) for p in few
            ),
            "fusion_scale_on_selection_negatives": fusion_scale,
            "variants": metrics,
        },
    )
    for method, values in metrics.items():
        print(
            method,
            {k: values["evaluation"][k] for k in ("tp", "fp", "fn", "ap")},
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=("salamander", "lynx"))
    run({"salamander": SALAMANDER, "lynx": LYNX}[parser.parse_args().species])


if __name__ == "__main__":
    main()
