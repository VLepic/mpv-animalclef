"""Top-view gland localization and exp52-compatible local descriptors."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from experiments.salamander_gland import local

SIZE, CENTER = local.SIZE, local.CENTER


@dataclass
class Candidate:
    score: float
    center: np.ndarray
    span: np.ndarray
    mat: np.ndarray
    sil: np.ndarray
    dots: np.ndarray
    pores: int


def normalized(contour, gray, forward, anchor=None):
    mat, center, span = local.affine_axes(contour, forward)
    if min(span) < 4 or not 0.15 <= span[1] / span[0] <= 1.35:
        return None
    if anchor is not None:
        center = anchor
        mat[:, 2] = CENTER - mat[:, :2] @ center
    outline = cv2.transform(contour.astype(np.float32), mat).astype(np.int32)
    sil = np.zeros((SIZE, SIZE), np.uint8)
    cv2.drawContours(sil, [outline], -1, 255, -1)
    tile = cv2.warpAffine(gray, mat, (SIZE, SIZE))
    return mat, center, span, sil, local.dot_map(tile, sil), tile


def kernel(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def separate(contour, radius):
    """Break thin pigment bridges on the filled silhouette in source pixels."""
    x, y, w, h = cv2.boundingRect(contour)
    offset = np.array([x - 1, y - 1], np.int32)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(mask, [contour - offset], -1, 255, -1)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel(radius))
    pieces = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [p + offset for p in pieces if cv2.contourArea(p) >= 35]


def pore_group(dots, tile, sil, mat, span):
    """Reject boundary artifacts and find a compact group in isotropic source pixels."""
    safe = cv2.erode(sil, kernel(2))
    background = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, kernel(6))
    valid = []
    for point in dots:
        x, y = np.rint(point).astype(int)
        if safe[y, x] and int(background[y, x]) - int(tile[y, x]) >= 22:
            valid.append(point)
    if not valid:
        return np.empty((0, 2))
    source = cv2.transform(np.float32(valid)[:, None], cv2.invertAffineTransform(mat))[
        :, 0
    ]
    distances = np.linalg.norm(source[:, None] - source[None], axis=2)
    # An elongated gland can be several widths long.
    radius = max(4, min(0.62 * span[0], 1.65 * span[1]))
    support = np.maximum(0, 1 - (distances / radius) ** 2).sum(axis=1)
    return source[distances[support.argmax()] <= radius]


def restrict_to_group(contour, group, width):
    """Keep gland tissue around the pore hull, with a margin for the yellow rim."""
    x, y, w, h = cv2.boundingRect(contour)
    offset = np.int32([x, y])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(
        mask, cv2.convexHull(np.rint(group).astype(np.int32) - offset), 255
    )
    mask = cv2.dilate(mask, kernel(max(3, round(0.42 * width))))
    sil = np.zeros_like(mask)
    cv2.drawContours(sil, [contour - offset], -1, 255, -1)
    pieces = cv2.findContours(mask & sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return max(pieces, key=cv2.contourArea) + offset


def box_distance(center, box):
    side = np.maximum(1, box[2:] - box[:2])
    return np.linalg.norm(
        np.maximum(0, np.maximum(box[:2] - center, center - box[2:])) / side
    )


def candidates(gray, yellow, body, area, box, robust, head):
    contours = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    found = []
    for raw in contours:
        raw_area = cv2.contourArea(raw)
        if (
            raw_area < max(35, area * 0.000075)
            or raw_area > (0.35 if robust else 0.17) * area
        ):
            continue
        pieces = (
            separate(raw, max(2, round(0.016 * np.sqrt(area)))) if robust else [raw]
        )
        for contour in pieces:
            size = cv2.contourArea(contour)
            if size < max(35, area * 0.000075) or size > 0.17 * area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            forward = [x + w / 2, y + h / 2] - body
            rep = normalized(contour, gray, forward)
            if rep is None:
                continue
            mat, c, span, sil, dots, tile = rep
            group = pore_group(dots, tile, sil, mat, span)
            pores = len(group)
            if robust and pores >= 4:
                core = restrict_to_group(contour, group, span[1])
                center = np.median(group, axis=0)
                refined = (
                    normalized(core, gray, forward, anchor=center)
                    if cv2.contourArea(core) >= 35
                    else None
                )
                if refined is not None:
                    mat, c, span, sil, dots, _ = refined
                    size = cv2.contourArea(core)
            dist = box_distance(c, box) if np.all(box[2:] > box[:2]) else np.inf
            prior = 1.35 * (max(0, 1 - dist / 0.4) if head else int(dist == 0))
            count = pores if robust else len(dots)
            score = 1.6 * np.log1p(min(count, 35)) + prior + 0.18 * np.log1p(size)
            score -= max(0, 0.28 - span[1] / span[0]) * 4
            found.append(Candidate(score, c, span, mat, sil, dots, pores))
    return sorted(found, key=lambda p: -p.score)


def pick(pool, body, use_head):
    pairs = []
    for a, b in combinations(pool[:7], 2):
        if min(len(a.dots), len(b.dots)) < 2:
            continue
        direction = (a.center + b.center) / 2 - body
        direction /= max(1, np.linalg.norm(direction))
        delta = a.center - b.center
        length = (a.span[0] + b.span[0]) / 2
        along = abs(delta @ direction) / length
        across = delta @ [-direction[1], direction[0]] / length
        ratio = min(a.span[0], b.span[0]) / max(a.span[0], b.span[0])
        if 0.48 < abs(across) < 2.8 and along < 0.9 and ratio > 0.43:
            merit = (a.score + b.score) / 2 - 0.6 * along
            pairs.append((merit, a if across > 0 else b, min(a.pores, b.pores)))
    if pairs:
        merit, right, support = max(pairs, key=lambda p: p[0])
        if not use_head or merit >= pool[0].score - 1.35:
            return right, support, True
    return pool[0], pool[0].pores, False


def select(found, body, box, meta, head):
    global_best, _, _ = pick(found, body, head)
    if not head:
        return global_best, "global"
    # Confidence stored for silhouette_endpoint belongs to the rejected SAM proposal.
    plausible = (
        meta["method"] == "sam"
        and (meta["confidence"] or 0) >= 0.45
        or meta["method"] == "silhouette_endpoint"
    )
    if plausible and meta["yellow_pixels"] > 0 and np.all(box[2:] > box[:2]):
        nearby = [p for p in found if box_distance(p.center, box) <= 0.24]
        if nearby:
            best, support, paired = pick(nearby, body, True)
            if (
                support >= (3 if paired else 6)
                and best.score >= global_best.score - 1.15
            ):
                return best, "head_pair" if paired else "head_single"
    return global_best, "soft_global"


def describe(p, yellow, gray, scale, mode):
    ctx = p.mat.copy() / 3
    ctx[:, 2] += CENTER - CENTER / 3
    neck = cv2.warpAffine(yellow, ctx, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    patch_mat = p.mat * 1.55
    patch_mat[:, 2] += [210, 105] - CENTER * 1.55
    patch = cv2.warpAffine(gray, patch_mat, (340, 210))
    valid = cv2.erode((patch > 10).astype("uint8"), np.ones((7, 7), np.uint8))
    patch = cv2.createCLAHE(2.0, (6, 4)).apply(patch)
    kp, des = cv2.SIFT_create(nfeatures=180, contrastThreshold=0.025).detectAndCompute(
        patch, valid
    )
    root = (
        None
        if des is None
        else np.sqrt(des / np.maximum(des.sum(axis=1, keepdims=True), 1))
    )
    return dict(
        points=np.float32([k.pt for k in kp]).reshape(-1, 2),
        descriptors=root,
        center=p.center / scale,
        span=p.span / scale,
        dots=p.dots,
        shape=p.sil,
        neck=neck,
        strength=p.score,
        mode=mode,
    )


def locate(image_id, view="top", *, head=True, robust=True):
    if view != "top":
        return local.locate(image_id, view)
    rec = local.RECORDS[image_id]
    rgb = cv2.imread(str(local.SEG / rec["rgb_path"]))
    scale = min(1, 1500 / max(rgb.shape[:2]))
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    yellow = cv2.inRange(
        cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV), (12, 65, 55), (48, 255, 255)
    )
    moments = cv2.moments((rgb.max(axis=2) > 15).astype("uint8"))
    area = moments["m00"]
    body = np.array([moments["m10"], moments["m01"]]) / max(1, area)
    meta = local.HEAD[str(image_id)]
    box = np.asarray(meta["box_in_body"]) * scale
    # Brown skin can bridge both glands in the broad HSV mask. Identify saturated
    # yellow cores at an image-relative contrast, retaining the full mask for neck context.
    pigment = yellow
    if robust and yellow.any():
        b, g, r = cv2.split(rgb)
        chroma = np.minimum(g, r).astype(np.int16) - b
        cutoff = max(14, 0.45 * np.percentile(chroma[yellow > 0], 85))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
        oversized = np.max(
            stats[:, cv2.CC_STAT_WIDTH : cv2.CC_STAT_HEIGHT + 1], axis=1
        ) > 0.50 * np.sqrt(area)
        pigment = np.where(~oversized[labels] | (chroma >= cutoff), yellow, 0).astype(
            np.uint8
        )
    found = candidates(gray, pigment, body, area, box, robust, head)
    if not found:
        return None
    best, mode = select(found, body, box, meta, head)
    return describe(best, yellow, gray, scale, mode)
