"""Review dark-spot proposals and compare manually selected spots across flanks."""

import json
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.hsu_reproduction.data import LYNX
from baseline.features import write_json

HERE = Path(__file__).resolve().parent


def proposals(gray, body):
    interior = cv2.erode(body.astype("uint8"), np.ones((19, 19), np.uint8)) > 0
    gauss = cv2.GaussianBlur(gray, (0, 0), 8)
    small = cv2.GaussianBlur(gray, (0, 0), 2)
    normalized = (gauss - small) / np.maximum(gauss, 0.15)
    valid = interior & (normalized > 0.04)
    valid &= normalized == cv2.dilate(normalized, np.ones((9, 9), np.uint8))
    y, x = np.where(valid)
    order = np.argsort(-normalized[y, x], kind="stable")[:34]
    return np.column_stack((x[order], y[order])).tolist()


def review():
    d = HERE / "runs" / LYNX
    source = d / "annotation_inputs"
    records = {}
    rows = pd.read_csv(d / "splits.csv", dtype={"annotation_id": str})
    for page, group in enumerate(batched(rows.annotation_id, 6), 1):
        sheet = Image.new("RGB", (800, ((len(group) + 1) // 2) * 407), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for j, ident in enumerate(group):
            pic = Image.open(source / f"{ident}.png").convert("RGB")
            body = np.asarray(Image.open(source / f"{ident}_body.png")) > 0
            gray = cv2.cvtColor(np.asarray(pic), cv2.COLOR_RGB2GRAY)
            points = proposals(gray.astype(np.float32) / 255, body)
            records[ident] = points
            x, y = j % 2 * 400, j // 2 * 407 + 19
            sheet.paste(pic, (x, y))
            draw.text((x + 4, y - 17), f"#{ident}", fill="white")
            for i, (px, py) in enumerate(points, 1):
                draw.ellipse(
                    (px + x - 2, py + y - 2, px + x + 2, py + y + 2),
                    outline="#54f8ec",
                    width=1,
                )
                draw.text(
                    (px + x + 3, py + y - 5),
                    str(i),
                    fill="#ffffff",
                    stroke_width=1,
                    stroke_fill="#002d32",
                )
        sheet.save(d / f"review_{page:02d}.png")
    write_json(d / "point_proposals.json", records)


def sift_at_points(gray, points):
    if not len(points):
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    # Orient the sampling window by the dominant local image gradient.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    kernel = cv2.getGaussianKernel(17, 5)
    weights = kernel @ kernel.T
    keypoints = []
    for x, y in points:
        y0, x0 = y - 8, x - 8
        bins = (angle[y0 : y + 9, x0 : x + 9] / 10).astype(int) % 36
        w = magnitude[y0 : y + 9, x0 : x + 9] * weights
        orientation = (
            np.bincount(bins.ravel(), weights=w.ravel(), minlength=36).argmax() * 10
        )
        keypoints.append(cv2.KeyPoint(float(x), float(y), 17, float(orientation)))
    actual, desc = cv2.SIFT_create().compute(gray, keypoints)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-6))
    return np.asarray([p.pt for p in actual], np.float32), desc


def manual_features(rows, source, arrays, records):
    destination = source.parent
    candidate = json.loads((destination / "point_proposals.json").read_text())
    evidence, manifest = [], []
    for i, ident in enumerate(rows.annotation_id):
        data = records.get(ident, {})
        choices = data.get("accept", [])
        candidates = candidate[ident]
        xy = [candidates[k - 1] for k in choices] + data.get("add", [])
        points = np.asarray(xy, dtype=int).reshape((-1, 2))
        rgb = np.asarray(Image.open(source / f"{ident}.png").convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        valid = ((points >= 8) & (points < np.asarray(gray.shape[::-1]) - 8)).all(
            axis=1
        )
        points, desc = sift_at_points(gray, points[valid])
        kpts = arrays["keypoints"][i, : arrays["counts"][i]]
        if len(points):
            distance = np.linalg.norm(kpts[:, None] - points[None, :], axis=2)
            nearest = distance.argmin(axis=1)
            distances = distance[np.arange(len(kpts)), nearest]
            spot = np.where(distances <= 10, nearest, -1)
            weight = np.maximum(1 - distances / 12, 0)
            area = (
                (kpts >= points.min(axis=0) - 12) & (kpts <= points.max(axis=0) + 12)
            ).all(axis=1)
        else:
            spot = np.full(len(kpts), -1)
            weight = np.zeros(len(kpts))
            area = np.zeros(len(kpts), dtype=bool)
        scale = 1024 / max(gray.shape)
        evidence.append((points * scale, desc, spot, weight, area, kpts * scale))
        manifest.append(
            {
                "annotation_id": ident,
                "annotation_source": "agent_reviewed_points"
                if len(points)
                else "unreadable_or_unreviewed",
                "points": json.dumps(points.astype(int).tolist()),
                "n_points": len(points),
            }
        )
    return evidence, manifest


def point_scores(a, b, left, right, confidence):
    from experiments.spot_segmentation.matching import (
        geometric_inliers,
        grid_cells,
        weighted_score,
    )

    xa, da, sa, wa, ra, ka = a
    xb, db, sb, wb, rb, kb = b
    roi = ra[left] & rb[right]
    region_score, _ = weighted_score(
        confidence[roi], grid_cells(ka[left[roi]]), grid_cells(kb[right[roi]])
    )
    score, _ = weighted_score(
        confidence * np.minimum(wa[left], wb[right]), sa[left], sb[right]
    )
    descriptor_score = 0.0
    if min(len(xa), len(xb)) >= 3:
        similarity = da @ db.T
        r = similarity.argmax(axis=1)
        l = np.flatnonzero(similarity.argmax(axis=0)[r] == np.arange(len(xa)))
        matched = r[l]
        keep = geometric_inliers(xa[l], xb[matched])
        if keep.sum() >= 3:
            descriptor_score = float(
                np.maximum(similarity[l[keep], matched[keep]] - 0.5, 0).sum()
            )
    return {
        "rgb_reviewed_regions": region_score,
        "spots_sift": descriptor_score,
        "spots_weighted": score,
        "annotations_available": int(min(len(xa), len(xb)) >= 3),
    }


if __name__ == "__main__":
    review()
