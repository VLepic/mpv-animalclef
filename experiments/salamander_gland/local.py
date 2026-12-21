"""Locate perforated yellow markings and compare their dots, outlines and neck context."""

import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from experiments.post40.salamanders import RECORDS, ROOT, SEG

OUT = Path(__file__).resolve().parent
HEAD = json.loads((ROOT / "outputs/salamander_heads/crops.json").read_text())
SIZE = 112
CENTER = np.array([56.0, 56.0])


def affine_axes(contour, forward):
    pts = contour[:, 0].astype(np.float32)
    cov = cv2.moments(contour)
    area = cov["m00"]
    mean = np.array([cov["m10"], cov["m01"]]) / area
    _, axes = np.linalg.eigh(
        np.array([[cov["mu20"], cov["mu11"]], [cov["mu11"], cov["mu02"]]]) / area
    )
    axis = axes[:, -1]
    if axis @ forward < 0:
        axis = -axis
    basis = np.array([axis, [-axis[1], axis[0]]])
    p = (pts - mean) @ basis.T
    span = p.max(axis=0) - p.min(axis=0)
    # Independently normalize length and visible width for foreshortening.
    linear = np.diag([78 / max(1, span[0]), 39 / max(1, span[1])]) @ basis
    return np.column_stack([linear, CENTER - linear @ mean]), mean, span


def dot_map(gray, sil):
    inner = cv2.erode(sil, np.ones((3, 3), np.uint8))
    # Dark local depressions inside the filled yellow contour.
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    )
    n, _, stats, centers = cv2.connectedComponentsWithStats(
        ((blackhat > 32) & (inner > 0)).astype(np.uint8)
    )
    pts = []
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if 2 <= area <= 95 and max(w, h) <= 16 and min(w, h) / max(w, h) >= 0.22:
            pts.append(centers[i])
    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def selected_gland(image_id, view, *, paired=False):
    rec = RECORDS[image_id]
    rgb = cv2.imread(str(SEG / rec["rgb_path"]))
    h, w = rgb.shape[:2]
    scale = min(1.0, 1500 / max(h, w))
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    yellow = cv2.inRange(hsv, (12, 65, 55), (48, 255, 255))
    black = (rgb.max(axis=2) > 15).astype("uint8")
    m = cv2.moments(black)
    body = np.array([m["m10"], m["m01"]]) / max(m["m00"], 1)
    box = np.array(HEAD[str(image_id)]["box_in_body"]) * scale
    has_box = box[2] > box[0]
    (box[:2] + box[2:]) / 2 if has_box else body
    contours = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 35 or area < 0.000075 * m["m00"] or area > 0.17 * m["m00"]:
            continue
        x, y, cw, ch = cv2.boundingRect(contour)
        ref = np.array([x + cw / 2, y + ch / 2])
        orientation = ref - body
        mat, c, span = affine_axes(contour, orientation)
        if min(span) < 4 or not 0.15 <= span[1] / span[0] <= 1.35:
            continue
        inside = has_box and np.all(c >= box[:2]) and np.all(c <= box[2:])
        local_contour = cv2.transform(contour.astype(np.float32), mat)
        sil = np.zeros((SIZE, SIZE), np.uint8)
        cv2.drawContours(sil, [local_contour.astype(np.int32)], -1, 255, -1)
        tile = cv2.warpAffine(rgb_gray, mat, (SIZE, SIZE))
        dots = dot_map(tile, sil)
        # Distinct dark pores distinguish the gland from other yellow spots.
        value = (
            1.6 * np.log1p(min(len(dots), 35))
            + 1.35 * int(inside)
            + 0.18 * np.log1p(area)
        )
        value -= max(0, 0.28 - span[1] / span[0]) * 4
        found.append((value, c, span, mat, sil, dots))
    if not found:
        return None
    found.sort(key=lambda a: -a[0])
    # In a dorsal view use the handedness of the two head markings with
    # the direction from the body towards the head. Side photos may show just one.
    best = found[0]
    if view == "top":
        pairs = []
        for i, a in enumerate(found[:7]):
            for b in found[i + 1 : 7]:
                if min(len(a[5]), len(b[5])) < 2:
                    continue
                mid = (a[1] + b[1]) / 2
                direction = mid - body
                direction /= max(1, np.linalg.norm(direction))
                across = np.array([-direction[1], direction[0]])
                delta = a[1] - b[1]
                length = (a[2][0] + b[2][0]) / 2
                lateral = delta @ across
                if (
                    0.48 < abs(lateral) / length < 2.8
                    and abs(delta @ direction) / length < 0.9
                    and min(a[2][0], b[2][0]) / max(a[2][0], b[2][0]) > 0.43
                ):
                    v = (a[0] + b[0]) / 2 - 0.6 * abs(delta @ direction) / length
                    pairs.append((v, a, b) if lateral > 0 else (v, b, a))
        if pairs:
            _, best, opposite = max(pairs, key=lambda t: t[0])
            if paired:
                return rgb_gray, yellow, scale, best, opposite
    if paired:
        return None
    return rgb_gray, yellow, scale, best


def locate(image_id, view):
    selection = selected_gland(image_id, view)
    if selection is None:
        return None
    rgb_gray, yellow, scale, best = selection
    value, c, span, mat, sil, dots = best
    # Neck context covers 2.8 gland lengths behind the gland; coordinates
    # follow the same gland axes as the dot constellation.
    ctx = mat.copy() / 3
    ctx[:, 2] += CENTER - CENTER / 3
    neck = cv2.warpAffine(yellow, ctx, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    # Normalize the gland and surrounding skin to a common scale for local descriptors.
    patch_mat = mat * 1.55
    patch_mat[:, 2] += np.array([210.0, 105.0]) - CENTER * 1.55
    gray_patch = cv2.warpAffine(rgb_gray, patch_mat, (340, 210))
    valid = cv2.erode((gray_patch > 10).astype("uint8"), np.ones((7, 7), np.uint8))
    gray_patch = cv2.createCLAHE(2.0, (6, 4)).apply(gray_patch)
    kp, des = cv2.SIFT_create(nfeatures=180, contrastThreshold=0.025).detectAndCompute(
        gray_patch, valid
    )
    xy = np.float32([k.pt for k in kp]).reshape(-1, 2)
    root = (
        None
        if des is None
        else np.sqrt(des / np.maximum(des.sum(axis=1, keepdims=True), 1))
    )
    return {
        "points": xy,
        "descriptors": root,
        "center": c / scale,
        "span": span / scale,
        "dots": dots,
        "shape": sil,
        "neck": neck,
        "strength": value,
    }


@lru_cache(maxsize=64)
def triples(n):
    return np.array(list(combinations(range(n), 3)), int)


def indexed(g):
    if g is None or not 4 <= len(g["dots"]) <= 45:
        return None
    points = g["dots"]
    tri = triples(len(points))
    xy = points[tri]
    edges = np.linalg.norm(xy[:, [1, 2, 0]] - xy[:, [2, 0, 1]], axis=2)
    order = np.argsort(edges, axis=1)
    lens = np.take_along_axis(edges, order, axis=1)
    vert = np.take_along_axis(tri, order, axis=1)
    p = points[vert]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    keep = (lens[:, 0] > 5) & (lens[:, 2] > 15) & (abs(cross) > 70)
    if not keep.any():
        return None
    lens = lens[keep]
    feat = np.column_stack(
        [
            lens[:, 0] / lens[:, 2],
            lens[:, 1] / lens[:, 2],
            np.log(lens[:, 2]) * 0.28,
            np.sign(cross[keep]),
        ]
    )
    return feat, cKDTree(feat), vert[keep]


def dice(a, b):
    return (
        2
        * np.count_nonzero((a > 0) & (b > 0))
        / max(1, np.count_nonzero(a) + np.count_nonzero(b))
    )


def compare(a, b, ia, ib):
    if ia is None or ib is None:
        return np.zeros(8)
    pa, pb = a["dots"], b["dots"]
    fa, _, va = ia
    _, tree, vb = ib
    # Uniformly subsample triangles for bounded work on highly speckled patches.
    ix = np.linspace(0, len(fa) - 1, min(len(fa), 350), dtype=int)
    dist, idx = tree.query(fa[ix])
    rank = np.argsort(dist, kind="stable")[:55]
    at, bt = pa[va[ix[rank]]], pb[vb[idx[rank]]]
    da, db = at[:, 2] - at[:, 0], bt[:, 2] - bt[:, 0]
    denom = (da * da).sum(axis=1)
    co = (da * db).sum(axis=1) / denom
    sn = (da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]) / denom
    rot = np.stack([co, -sn, sn, co], axis=1).reshape(-1, 2, 2)
    shift = bt.mean(axis=1) - (rot @ at.mean(axis=1)[:, :, None])[:, :, 0]
    mapped = pa @ rot.transpose(0, 2, 1) + shift[:, None, :]
    # Bidirectional nearest-neighbour consistency prevents counting a dot twice.
    d = np.linalg.norm(mapped[:, :, None] - pb[None, None, :], axis=3)
    nearest = d.argmin(axis=2)
    mutual = np.take_along_axis(d.argmin(axis=1), nearest, axis=1) == np.arange(len(pa))
    err = d.min(axis=2)
    good = mutual & (err < 3.4)
    count = good.sum(axis=1)
    merit = (good * np.maximum(0, 1 - err / 6)).sum(axis=1)
    win = merit.argmax()
    transform = np.column_stack([rot[win], shift[win]])
    aligned = cv2.warpAffine(
        a["shape"], transform, (SIZE, SIZE), flags=cv2.INTER_NEAREST
    )
    # Conjugate the gland-space warp into the context thumbnail coordinates.
    neck_shift = shift[win] / 3 + (np.eye(2) - rot[win]) @ (CENTER * 2 / 3)
    warped = cv2.warpAffine(
        a["neck"],
        np.column_stack([rot[win], neck_shift]),
        (SIZE, SIZE),
        flags=cv2.INTER_NEAREST,
    )
    region = np.ones((SIZE, SIZE), np.uint8)
    cv2.ellipse(region, (56, 56), (21, 12), 0, 0, 360, 0, -1)
    return np.array(
        [
            count[win],
            merit[win],
            count[win] / min(len(pa), len(pb)),
            count[win] / max(len(pa), len(pb)),
            dice(aligned, b["shape"]),
            dice(warped * region, b["neck"] * region),
            abs(np.log((a["span"][1] / a["span"][0]) / (b["span"][1] / b["span"][0]))),
            min(a["strength"], b["strength"]),
        ]
    )


def texture(a, b):
    if a is None or b is None or min(len(a["points"]), len(b["points"])) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    bf = cv2.BFMatcher()
    first = bf.knnMatch(a["descriptors"], b["descriptors"], k=2)
    back = bf.match(b["descriptors"], a["descriptors"])
    pairs = [
        (m.queryIdx, m.trainIdx)
        for m, n in first
        if m.distance < 0.85 * n.distance and back[m.trainIdx].trainIdx == m.queryIdx
    ]
    if len(pairs) < 4:
        return [len(pairs), 0.0, 0.0, 0.0]
    i, j = np.array(pairs).T
    x, y = a["points"][i], b["points"][j]
    mat, mask = cv2.estimateAffine2D(
        x, y, ransacReprojThreshold=4, maxIters=300, confidence=0.99
    )
    if mat is None:
        return [len(pairs), 0.0, 0.0, 0.0]
    linear = mat[:, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    if (
        np.linalg.det(linear) <= 0
        or singular.min() < 0.38
        or singular.max() > 2.8
        or np.linalg.norm(mat @ np.array([210.0, 105.0, 1]) - np.array([210.0, 105.0]))
        > 70
    ):
        return [len(pairs), 0.0, 0.0, 0.0]
    good = x[mask.ravel().astype(bool)]
    near = np.linalg.norm((good - [210, 105]) / [65, 35], axis=1) < 1.15
    return [
        len(pairs),
        len(good),
        int(near.sum()),
        np.log1p(cv2.contourArea(cv2.convexHull(good))),
    ]
