"""Recompute three-view geometry with finer SIFT extraction on the original masked body."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import evaluate
import measure
import numpy as np
import pandas as pd

from experiments.graphs import META, ROOT
from experiments.lynx_registered_fur import DATA

DEST = measure.DEST / "720"
SIZE = 720


def image_points(key):
    record = RECORDS[key]
    assert record["status"] == "sam_mask"
    frame = cv2.imread(str(DATA / META.at[key, "path"]), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(DIR / record["mask_path"]), cv2.IMREAD_GRAYSCALE)
    x, y, r, b = record["crop_box"]
    img = frame[y:b, x:r]
    body = (mask[y:b, x:r] > 0) & (img > 5)
    scale = SIZE / max(img.shape)
    h, w = (max(1, round(n * scale)) for n in img.shape)
    ox, oy = (SIZE - w) // 2, (SIZE - h) // 2
    tile = np.zeros((SIZE, SIZE), np.uint8)
    visible = np.zeros_like(tile)
    tile[oy : oy + h, ox : ox + w] = cv2.resize(
        img, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    visible[oy : oy + h, ox : ox + w] = cv2.resize(
        body.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST
    )
    inside = cv2.distanceTransform(np.pad(visible, 1), cv2.DIST_L2, 3)[1:-1, 1:-1] > 15
    local = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(tile)
    kp, desc = cv2.SIFT_create(
        nfeatures=1000, contrastThreshold=0.015
    ).detectAndCompute(local, inside.astype(np.uint8) * 255)
    if kp:
        xy = np.float32([p.pt for p in kp])
        desc = np.sqrt(desc / np.maximum(1.0e-8, desc.sum(1, keepdims=True)))
        yy, xx = np.where(inside)
        box = (xy - [xx.min(), yy.min()]) / np.maximum([np.ptp(xx), np.ptp(yy)], 1)
        torso = (
            (box[:, 0] >= 0.15)
            & (box[:, 0] <= 0.85)
            & (box[:, 1] >= 0.15)
            & (box[:, 1] <= 0.70)
        )
    else:
        xy = np.empty((0, 2), "f")
        desc = np.empty((0, 128), "f")
        torso = np.empty(0, bool)
    return key, (xy * (288 / SIZE), desc, torso), max(img.shape), min(img.shape)


def run():
    global DIR, RECORDS
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    inventories = {}
    todo = set()
    for prefix in ("", "within_"):
        original = pd.read_csv(measure.DEST / f"{prefix}measurements.csv.gz")
        pairs = original.loc[original.valid_edges >= 2, evaluate.KEY]
        by = pd.read_csv(measure.DEST / f"{prefix}shortlist.csv.gz")
        small = by.merge(pairs, on=evaluate.KEY, validate="many_to_one")
        small.to_csv(DEST / f"{prefix}shortlist.csv.gz", index=False)
        inventories[prefix] = set(pairs.itertuples(index=False, name=None))
        todo.update(inventories[prefix])
    ids = sorted({k for t in todo for k in t})
    edges = sorted({pair for t in todo for pair in combinations(t, 2)})
    print("triples", len(todo), "pairs", len(edges), "photos", len(ids), flush=True)
    manifest = (
        ROOT / "outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json"
    )
    DIR = Path(json.loads(manifest.read_text())["root"])
    RECORDS = {
        int(r["image_id"]): r for r in json.loads((DIR / "records.json").read_text())
    }
    measure.POINTS = {}
    records = []
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as pool:
        for i, points, long, short in pool.map(image_points, ids, chunksize=4):
            measure.POINTS[i] = points
            records.append(
                {
                    "image_id": i,
                    "long_side": long,
                    "short_side": short,
                    "points": len(points[0]),
                    "central": int(points[2].sum()),
                }
            )
    pd.DataFrame(records).to_csv(DEST / "feature_coverage.csv", index=False)
    print("features", len(records), flush=True)
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as pool:
        measure.MATCHES = dict(pool.map(measure.match, edges, chunksize=8))
    tri = sorted(todo)
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as pool:
        result = list(pool.map(measure.triangle, tri, chunksize=64))
    frame = pd.DataFrame(
        result,
        columns=[
            "a",
            "b",
            "c",
            "valid_edges",
            "central_tracks",
            "spread",
            "projection",
            "cycle",
        ],
    ).set_index(evaluate.KEY)
    for prefix, triples in inventories.items():
        frame.loc[sorted(triples)].to_csv(DEST / f"{prefix}measurements.csv.gz")
    print("fits", frame.cycle.notna().sum(), flush=True)
    evaluate.DEST = DEST
    evaluate.main()


if __name__ == "__main__":
    run()
