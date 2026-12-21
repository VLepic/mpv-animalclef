"""Retrieve cross-day turtle pairs and verify off-anchor scutes in registered mask crops."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from experiments import turtle_cross_side_evaluation as head
from experiments import turtle_transfer_evaluation as transfer
from experiments.turtle_historical_head_lora import crop_path
from experiments.turtle_scute_regions import regions

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
OLD = DEST.parent / "172_turtle_stable_head_merges"
FRESH = DEST.parent / "169_turtle_cross_side_transfer"
N = 112
WIDTH = 192
PHOTO = [
    "miew",
    "miew_margin",
    "body",
    "body_margin",
    "historical",
    "historical_margin",
    "cross",
    "cross_margin",
]
GEOM = [
    "matches",
    "inliers",
    "anchors",
    "spread",
    "error",
    "scutes",
    "wrong_shift",
    "advantage",
    "quality",
]


def parents_and_rows():
    meta, pop = head.sources()
    parents = {}
    for path in sorted(OLD.glob("*_after_season_predictions.csv")):
        name = path.name.split("_after_season")[0]
        parents[name] = pd.read_csv(path, dtype=str).set_index("image_id")[
            ["before", "fixed_one_day"]
        ]
        parents[name].index = parents[name].index.astype(int)
    cal = pd.read_csv(
        DEST.parent / "168_turtle_cross_side_heads/cal_predictions.csv", dtype=str
    ).set_index("image_id")
    cal.index = cal.index.astype(int)
    parents["cal"] = cal[["parent75"]].rename(columns={"parent75": "before"})
    # Fixed 172 uses positive directed proposals and a single identical known day.
    base = cal.parent75
    fixed = base.copy()
    for _, g in cal.groupby("directed_fixed_zero"):
        if g.parent75.nunique() > 1 and meta.date.loc[g.index].nunique() == 1:
            fixed.loc[g.index] = g.parent75.iloc[0]
    parents["cal"]["fixed_one_day"] = fixed
    rows = {name: p.index for name, p in parents.items()}
    rows["fit"] = pop["fit"].index
    return meta, parents, rows


def retrieve():
    meta, _, panels = parents_and_rows()
    banks = [head.inputs(), transfer.banks()]
    rows = []
    for panel, photos in panels.items():
        ids, bank, pose = banks[
            int(panel in ("animals_a", "animals_b", "mixed_a", "mixed_b"))
        ]
        keys, pairs = head.data_for(photos, ids, bank, pose)
        days = meta.date.loc[keys]
        assert days.notna().all()
        different = days.to_numpy()[:, None] != days.to_numpy()[None, :]
        keep = np.zeros_like(different)
        a, b = np.triu_indices(len(keys), 1)
        for field in ("miew", "body", "historical", "cross"):
            mat = np.zeros((len(keys), len(keys)), np.float32)
            mat[a, b] = mat[b, a] = pairs[field]
            mat[~different] = -np.inf
            best = np.argpartition(mat, -12, axis=1)[:, -12:]
            np.put_along_axis(keep, best, True, axis=1)
        good = (
            different[a, b]
            & (keep[a, b] | keep[b, a])
            & (pairs.miew_margin >= -0.15)
            & (pairs.body_margin >= -0.15)
        )
        frame = pairs.loc[good, PHOTO].copy()
        x, y = keys.to_numpy()[a[good]], keys.to_numpy()[b[good]]
        frame["a"], frame["b"], frame["panel"] = (
            np.minimum(x, y),
            np.maximum(x, y),
            panel,
        )
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DEST / "retrieved.csv.gz", index=False)
    print(out.groupby("panel").size().to_dict(), flush=True)


def crop_sources():
    return {
        int(r.image_id): ROOT / r.path
        for r in pd.read_csv(FRESH / "masks.csv").itertuples()
    }


def descriptor(image, mask):
    h, w = image.shape[:2]
    wh = (max(1, round(w * WIDTH / max(h, w))), max(1, round(h * WIDTH / max(h, w))))
    gray = cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), wh, interpolation=cv2.INTER_LINEAR
    )
    inside = cv2.resize(mask.astype("uint8"), wh, interpolation=cv2.INTER_NEAREST)
    edge = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    gray[inside == 0] = np.median(gray[inside > 0]) if inside.any() else 0
    sift = cv2.SIFT_create(nfeatures=N * 2, contrastThreshold=0.015)
    k, d = sift.detectAndCompute(gray, np.uint8(edge > 3))
    xy = np.zeros((N, 2), np.float32)
    desc = np.zeros((N, 128), np.float16)
    if d is not None:
        ix = np.argsort([-p.response for p in k], kind="stable")[:N]
        xy[: len(ix)] = [k[i].pt for i in ix]
        raw = d[ix]
        desc[: len(ix)] = np.sqrt(
            raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-8)
        )
    scutes = regions(image, mask)
    scutes[:, :2] *= WIDTH
    reg = np.full((40, 5), np.nan, np.float32)
    reg[: len(scutes)] = scutes
    return xy, desc, reg


def extract():
    table = pd.read_csv(DEST / "retrieved.csv.gz", usecols=["a", "b"])
    ids = np.union1d(table.a, table.b)
    paths = crop_sources()

    def get(key):
        with np.load(paths[key] if key in paths else crop_path(key)) as src:
            return descriptor(src["color"], src["mask"])

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        points, desc, scutes = map(np.stack, zip(*pool.map(get, ids)))
    np.savez(DEST / "local.npz", ids=ids, points=points, desc=desc, scutes=scutes)
    print("local photos", len(ids), flush=True)


def correspond(x, y, sc1, sc2, overlay=None):
    count = len(x)
    out = np.zeros(len(GEOM), np.float32)
    out[0] = count
    if count < 4:
        return out
    mat, mask = cv2.estimateAffinePartial2D(
        x,
        y,
        method=cv2.RANSAC,
        ransacReprojThreshold=4,
        maxIters=300,
        confidence=0.99,
        refineIters=5,
    )
    if mat is None:
        return out
    inds = np.flatnonzero(mask.ravel())
    out[1] = len(inds)
    if len(inds) < 4:
        return out
    xx, yy = x[inds], y[inds]
    # Greedy diverse anchors; multiple scales/orientations at one pixel count once.
    distance = np.minimum(cdist(xx, xx), cdist(yy, yy))
    chosen = [int(distance.sum(axis=0).argmax())]
    while len(chosen) < 6:
        closest = distance[:, chosen].min(axis=1)
        best = int(closest.argmax())
        if closest[best] < 9:
            break
        chosen.append(best)
    out[2] = len(chosen)
    if len(chosen) < 4:
        return out
    xx, yy = xx[chosen], yy[chosen]
    spread = min(
        cv2.contourArea(cv2.convexHull(xx)), cv2.contourArea(cv2.convexHull(yy))
    )
    if spread < 65:
        out[2] = 0
        return out
    # Least squares with no reflection, exclusively on the selected anchors.
    u, v = xx.T
    X = np.vstack(
        [
            np.column_stack([u, -v, np.ones(len(u)), np.zeros(len(u))]),
            np.column_stack([v, u, np.zeros(len(v)), np.ones(len(v))]),
        ]
    )
    p, q, tx, ty = np.linalg.lstsq(X, yy.T.ravel(), rcond=None)[0]
    transform = np.array([[p, -q], [q, p]])
    scale = np.hypot(p, q)
    error = np.linalg.norm(xx @ transform.T + [tx, ty] - yy, axis=1).max()
    if not (0.45 <= scale <= 2.2 and error <= 5):
        out[2] = 0
        return out
    out[3:5] = [np.sqrt(spread), error]
    if overlay is not None:
        overlay["anchors"] = (xx, yy)
    left = sc1[np.isfinite(sc1[:, 0])]
    right = sc2[np.isfinite(sc2[:, 0])]
    if not len(left) or not len(right):
        return out
    left = left[cdist(left[:, :2], xx).min(axis=1) >= 12]
    right = right[cdist(right[:, :2], yy).min(axis=1) >= 12]
    if not len(left) or not len(right):
        return out
    mapped = left[:, :2] @ transform.T + [tx, ty]
    areas = np.abs(left[:, None, 2] + 2 * np.log(scale) - right[:, 2])
    shape = np.abs(left[:, None, 3] - right[:, 3])
    counts = []
    for dx, dy in [(0, 0), (12, 0), (-12, 0), (0, 12), (0, -12)]:
        dist = cdist(mapped + [dx, dy], right[:, :2])
        best = dist.argmin(axis=1)
        ix = np.arange(len(left))
        ok = (
            (dist.argmin(axis=0)[best] == ix)
            & (dist[ix, best] <= 5.5 * min(1, scale))
            & (areas[ix, best] <= 0.75)
            & (shape[ix, best] <= 0.32)
        )
        counts.append(int(ok.sum()))
        if dx == dy == 0:
            if overlay is not None:
                overlay["scutes"] = (left[ix[ok], :2], right[best[ok], :2])
            out[8] = np.sum(1 - dist[ix, best][ok] / (5.5 * min(1, scale)))
    out[5:8] = [counts[0], max(counts[1:]), counts[0] - max(counts[1:])]
    return out


def indices(sim):
    # Require reciprocal 2-neighbour ratio and nonempty descriptor matches in both directions.
    import torch

    left, il = sim.topk(2, dim=2)
    right, ir = sim.topk(2, dim=1)
    j = il[:, :, 0]
    l0, l1 = left.unbind(dim=2)
    r0, r1 = right.unbind(dim=1)
    ok = (
        (l0 > 0.65)
        & ((1 - l0) < 0.64 * (1 - l1))
        & ((1 - r0) < 0.64 * (1 - r1)).gather(1, j)
    )
    ok &= ir[:, 0, :].gather(1, j) == torch.arange(j.shape[1], device=j.device)[None, :]
    batch, i = ok.nonzero(as_tuple=True)
    return torch.stack([batch, i, j[batch, i]], dim=1).cpu().numpy()


def match():
    import torch

    cv2.setNumThreads(1)
    t = (
        pd.read_csv(DEST / "retrieved.csv.gz", usecols=["a", "b"])
        .drop_duplicates()
        .sort_values(["a", "b"])
        .reset_index(drop=True)
    )
    with np.load(DEST / "local.npz") as data:
        ids = pd.Index(data["ids"])
        xy = data["points"]
        sc = data["scutes"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        d = torch.from_numpy(data["desc"]).to(device=device, dtype=torch.float32)
    xs, ys = ids.get_indexer(t.a), ids.get_indexer(t.b)
    results = []
    for start in range(0, len(xs), 192):
        a, b = xs[start : start + 192], ys[start : start + 192]
        sim = torch.bmm(d[a], d[b].transpose(1, 2))
        found = indices(sim)
        blocks = np.split(
            found[:, 1:], np.cumsum(np.bincount(found[:, 0], minlength=len(a)))[:-1]
        )
        for i, k in enumerate(blocks):
            results.append(
                correspond(xy[a[i], k[:, 0]], xy[b[i], k[:, 1]], sc[a[i]], sc[b[i]])
            )
    t[GEOM] = np.asarray(results)
    t.to_csv(DEST / "geometry.csv.gz", index=False)
    print(
        "unique pairs/registration/scutes",
        len(t),
        (t.anchors >= 4).sum(),
        ((t.scutes >= 2) & (t.advantage > 0)).sum(),
        flush=True,
    )


def synthetic():
    import torch

    cv2.setNumThreads(1)
    rows = pd.read_csv(DEST / "retrieved.csv.gz").query("panel=='fit'")
    rng = np.random.default_rng(186)
    samples = rng.choice(np.union1d(rows.a, rows.b), 48, replace=False)
    out = []
    paths = crop_sources()
    for key in samples:
        with np.load(paths[key] if key in paths else crop_path(key)) as src:
            img, mask = src["color"], src["mask"]
        h, w = mask.shape
        mat = cv2.getRotationMatrix2D(
            (w / 2, h / 2), float(rng.uniform(-12, 12)), float(rng.uniform(0.88, 1.08))
        )
        mat[:, 2] += rng.uniform(-0.02, 0.02, 2) * max(h, w)
        img2 = cv2.warpAffine(img, mat, (w, h))
        img2 = np.uint8(
            np.clip(
                img2.astype(float) * rng.uniform(0.83, 1.16) + rng.uniform(-8, 8),
                0,
                255,
            )
        )
        mask2 = (
            cv2.warpAffine(mask.astype("uint8"), mat, (w, h), flags=cv2.INTER_NEAREST)
            > 0
        )
        x, d, s = descriptor(img, mask)
        y, e, t = descriptor(img2, mask2)
        k = indices(torch.from_numpy(d.astype("f") @ e.astype("f").T)[None])
        out.append(
            dict(
                image_id=key,
                **dict(zip(GEOM, correspond(x[k[:, 1]], y[k[:, 2]], s, t))),
            )
        )
    pd.DataFrame(out).to_csv(DEST / "synthetic.csv", index=False)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "stage", choices=["retrieve", "extract", "match", "synthetic", "all"]
    )
    stage = arg.parse_args().stage
    for action in (retrieve, extract, match, synthetic):
        if stage in ("all", action.__name__):
            action()
