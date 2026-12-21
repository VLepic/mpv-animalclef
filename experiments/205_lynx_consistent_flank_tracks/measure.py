"""Measure three-view RootSIFT tracks with independent held-out spots."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from experiments.graphs import META, OUT, ROOT
from experiments.lynx_registered_fur import transform
from experiments.tied_submission import digest

DEST = Path(__file__).resolve().parent
OLD = OUT / "185_lynx_verified_small_merges"
FRESH = OUT / "189_lynx_merge_ari_transfer"
NAMES = [
    *(f"train_{i}" for i in range(4)),
    *(f"cal_{i}" for i in range(4)),
    "mixed",
    "full_capped",
    "unseen",
    "new_a",
    "new_b",
    "test",
]
STAGES = ["original", "main"]
EDGES = ((0, 1), (1, 2), (0, 2))


def panels():
    out = {}
    for name in NAMES:
        folder = FRESH if name.startswith("new") else OLD
        frame = pd.read_csv(folder / f"{name}_predictions.csv").set_index("image_id")
        out[name] = frame.rename(columns={"parent63": "original"})[STAGES]
    verified = OUT / "107_salamander_density_repeats/odevzdani"
    receipt = json.loads((verified / "kaggle_result.json").read_text())
    m = json.loads((FRESH / "manifest.json").read_text())
    for col, path, want in [
        ("original", verified / receipt["fileName"], receipt["downloaded_sha256"]),
        ("main", FRESH / m["filename"], m["sha256"]),
    ]:
        assert receipt["ref"] == m["parent_ref"] == 59720272
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want
        base = pd.read_csv(path).set_index("image_id").loc[out["test"].index, "cluster"]
        assert digest(base) == digest(out["test"][col])
    return out


def shortlist(base, controls=False):
    keys = base.index.to_numpy()
    lookup = {int(k): int(i) for i, k in enumerate(keys)}
    # Fixed retrieval on ALL same-flank population, including groups too large to change.
    nearest = set()
    ranks = {}
    for side in ["left", "right"]:
        idx = np.array(
            [i for i, k in enumerate(keys) if META.at[k, "orientation"] == side]
        )
        pos = VIDS.get_indexer(keys[idx])
        assert pos.min() >= 0
        sim = VECTORS[pos] @ VECTORS[pos].T
        np.fill_diagonal(sim, -np.inf)
        for i, row in enumerate(sim):
            others = np.argsort(-row, kind="stable")[: min(8, len(idx) - 1)]
            ranks[keys[idx[i]]] = list(keys[idx[others]])
            for j in others:
                nearest.add(tuple(sorted((keys[idx[i]], keys[idx[j]]))))
    nearest.update((a, b) for a, b in ANCHORS if a in lookup and b in lookup)
    valid = set(keys) & set(POINTS)
    pairs = sorted(
        (a, b)
        for a, b in nearest
        if a in valid
        and b in valid
        and META.at[a, "orientation"] == META.at[b, "orientation"]
    )
    result = {}
    for stage in STAGES:
        frame = base[stage]
        groups = frame.groupby(frame).groups
        tri = set()
        if controls:
            for a in valid:
                witnesses = [
                    key
                    for key in ranks.get(a, [])
                    if key in valid and frame[key] == frame[a]
                ]
                if len(witnesses) >= 2:
                    tri.add(tuple(sorted((a, *witnesses[:2]))))
            result[stage] = sorted(tri)
            continue
        for a, b in pairs:
            ga, gb = frame[a], frame[b]
            if ga == gb:
                continue
            one, two = groups[ga], groups[gb]
            if max(len(one), len(two)) > 6 or len(one) * len(two) > 16:
                continue
            for third in (*one, *two):
                if (
                    third != a
                    and third != b
                    and third in valid
                    and META.at[third, "orientation"] == META.at[a, "orientation"]
                ):
                    tri.add(tuple(sorted((a, b, third))))
        result[stage] = sorted(tri)
    return result


def features():
    global POINTS, VIDS, VECTORS, ANCHORS
    with np.load(OUT / "62_reference_gallery/lynx/miew.npz") as d:
        VIDS = pd.Index(d["image_id"])
        VECTORS = normalize(d["vectors"].astype("f"))
    hits = pd.read_csv(OUT / "194_visual_recaptures/lynx_matches.csv").query("strict")
    ANCHORS = {tuple(sorted((int(r.a), int(r.b)))) for r in hits.itertuples()}
    manifest = (
        ROOT / "outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json"
    )
    seg = Path(json.loads(manifest.read_text())["root"])
    valid = {
        int(r["image_id"])
        for r in json.loads((seg / "records.json").read_text())
        if r["status"] == "sam_mask"
    }
    POINTS = {}
    with np.load(OUT / "114_lynx_registered_fur/local.npz") as d:
        ids, starts, all_xy, all_desc, masks = (
            d[k] for k in ("ids", "starts", "xy", "desc", "seen")
        )
        for i, key in enumerate(ids):
            if key not in valid:
                continue
            s = slice(starts[i], starts[i + 1])
            xy = all_xy[s].astype("f")
            mask = np.unpackbits(masks[i], axis=-1).astype(bool)
            yy, xx = np.where(mask)
            if not len(xx) or len(xy) < 4:
                continue
            pixel = (xy / 3).astype(int).clip(0, 95)
            box = (xy / 3 - np.array([xx.min(), yy.min()])) / np.maximum(
                [np.ptp(xx), np.ptp(yy)], 1
            )
            torso = (
                mask[pixel[:, 1], pixel[:, 0]]
                & (box[:, 0] >= 0.15)
                & (box[:, 0] <= 0.85)
                & (box[:, 1] >= 0.15)
                & (box[:, 1] <= 0.70)
            )
            POINTS[int(key)] = (xy, all_desc[s].astype("f"), torso)


def inliers(a, b):
    if len(a) < 4:
        return None
    h, yes = transform(a, b)
    if h is None or yes.sum() < 4:
        return None
    # SIFT can report several orientations at one location. Count independent locations.
    if min(len(np.unique(np.round(p[yes], 0), axis=0)) for p in (a, b)) < 4:
        return None
    return np.vstack([h, [0.0, 0.0, 1.0]])


def match(pair):
    first, second = (POINTS[k] for k in pair)
    if min(len(first[0]), len(second[0])) < 4:
        return pair, (np.empty((0, 2), dtype=np.int16), False)
    matcher = cv2.BFMatcher()

    def nearest(a, b):
        return {
            m.queryIdx: m.trainIdx
            for m, n in matcher.knnMatch(a, b, k=2)
            if m.distance < 0.85 * n.distance
        }

    ab = nearest(first[1], second[1])
    ba = nearest(second[1], first[1])
    good = np.asarray(
        [(i, j) for i, j in ab.items() if ba.get(j) == i], dtype=np.int16
    ).reshape(-1, 2)
    strong = inliers(first[0][good[:, 0]], second[0][good[:, 1]]) is not None
    return pair, (good, strong)


def project(h, points):
    return points @ h[:2, :2].T + h[:2, 2]


def triangle(t, audit=None):
    keys = list(t)
    raw = [MATCHES[keys[i], keys[j]] for i, j in EDGES]
    flags = sum(int(item[1]) for item in raw)
    if audit is not None:
        audit["usable_edges"] = [bool(item[1]) for item in raw]
        audit["mutual_matches"] = [len(item[0]) for item in raw]
    empty = (flags, 0, 0.0, np.nan, np.nan)
    if flags < 3:
        return (*t, *empty)
    matches = [item[0] for item in raw]
    maps = [dict(m) for m in matches]
    tri = [
        (a, b, maps[1][b])
        for a, b in maps[0].items()
        if b in maps[1] and maps[2].get(a) == maps[1][b]
    ]
    if not tri:
        return (*t, *empty)
    tri = np.asarray(tri)
    coords = [POINTS[k][0] for k in keys]
    keep = np.logical_and.reduce([POINTS[k][2][tri[:, i]] for i, k in enumerate(keys)])
    tri = tri[keep]
    n = len(tri)
    if audit is not None:
        audit["central_tracks"] = n
    if n < 2:
        return (*t, flags, n, 0.0, np.nan, np.nan)
    locations = np.stack([coords[i][tri[:, i]] for i in range(3)])
    # Symmetric selection of the furthest pair under its smallest spread among all three views.
    dist = np.linalg.norm(
        locations[:, :, None, :] - locations[:, None, :, :], axis=-1
    ).min(axis=0)
    pick = np.array(np.unravel_index(dist.argmax(), dist.shape))
    spread = float(dist[tuple(pick)])
    if spread < 12:
        return (*t, flags, n, spread, np.nan, np.nan)
    tested = locations[:, pick, :]
    if audit is not None:
        audit["heldout_xy_per_photo"] = tested.tolist()
        audit["edges"] = []
    fitted = {}
    error = 0.0
    for (i, j), mm in zip(EDGES, matches, strict=True):
        x, y = coords[i][mm[:, 0]], coords[j][mm[:, 1]]
        train = np.logical_and.reduce(
            [
                np.linalg.norm(z[:, None, :] - tested[k][None, :, :], axis=2).min(
                    axis=1
                )
                > 5
                for k, z in [(i, x), (j, y)]
            ]
        )
        h = inliers(x[train], y[train])
        if audit is not None:
            detail = {
                "images": [int(t[i]), int(t[j])],
                "matches_after_exclusion": int(train.sum()),
            }
            if h is not None:
                # Count the residuals against the stored matrix itself.
                err = np.linalg.norm(project(h, x[train]) - y[train], axis=1)
                detail.update(
                    matrix=h.tolist(),
                    residual_within_3px=int(np.sum(err <= 3)),
                    heldout_error=np.linalg.norm(
                        project(h, tested[i]) - tested[j], axis=1
                    ).tolist(),
                )
            audit["edges"].append(detail)
        if h is None:
            return (*t, flags, n, spread, np.nan, np.nan)
        fitted[i, j] = h
        fitted[j, i] = np.linalg.inv(h)
        for src, dst in [(i, j), (j, i)]:
            error = max(
                error,
                np.linalg.norm(
                    project(fitted[src, dst], tested[src]) - tested[dst], axis=1
                ).max(),
            )
    cycle = 0.0
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        closed = fitted[k, i] @ fitted[j, k] @ fitted[i, j]
        cycle = max(
            cycle, np.linalg.norm(project(closed, tested[i]) - tested[i], axis=1).max()
        )
    return (*t, flags, n, spread, error, cycle)


def main(controls=False):
    global MATCHES
    prefix = "within_" if controls else ""
    cv2.setNumThreads(1)
    features()
    all_tri = set()
    inventory = []
    for name, base in panels().items():
        for stage, triples in shortlist(base, controls).items():
            inventory.extend((name, stage, *t) for t in triples)
            all_tri.update(triples)
    pd.DataFrame(inventory, columns=["panel", "stage", "a", "b", "c"]).to_csv(
        DEST / f"{prefix}shortlist.csv.gz", index=False
    )
    pairs = sorted({p for tri in all_tri for p in combinations(tri, 2)})
    tri = sorted(all_tri)
    print(
        "candidates",
        len(inventory),
        "unique triples",
        len(tri),
        "unique pairs",
        len(pairs),
        flush=True,
    )
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as pool:
        MATCHES = dict(pool.map(match, pairs, chunksize=48))
    print("matched", len(MATCHES), flush=True)
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as pool:
        result = list(pool.map(triangle, tri, chunksize=64))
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
    )
    frame.to_csv(DEST / f"{prefix}measurements.csv.gz", index=False)
    print("fits", frame.cycle.notna().sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--within", action="store_true")
    main(parser.parse_args().within)
