"""Propose stability-tested cuts within turtle clusters, independent of photo date."""

import argparse
import importlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import turtle_cross_side_evaluation as head
from experiments import turtle_transfer_evaluation as transfer

local = importlib.import_module("experiments.186_turtle_registered_scutes.registered")
DEST = Path(__file__).resolve().parent
BODY = head.BODY
FACE = (
    head.HEAD
    + head.CROSS
    + ["opposite", "same_side", "specialist_opposite", "historical_same"]
)
SHAPES = [(2, 2), (2, 3), (3, 3), (2, 4)]
METHODS = ["body", "head_body", "guarded", "two_scutes"]
OLD = local.DEST


def matrix(n, values):
    a, b = np.triu_indices(n, 1)
    s = np.full((n, n), -np.inf)
    s[a, b] = s[b, a] = values
    return s


def preprocess(pop, banks, meta):
    keys, frame = head.data_for(pop["fit"], *banks[0])
    y = meta.identity.loc[keys].to_numpy()
    n = len(keys)
    different = y[:, None] != y[None, :]
    keep = ~different
    a, b = np.triu_indices(n, 1)
    for field in ("miew", "body", "historical", "cross"):
        m = matrix(n, frame[field])
        m[~different] = -np.inf
        best = np.argpartition(m, -8, axis=1)[:, -8:]
        votes = np.zeros((n, n), bool)
        np.put_along_axis(votes, best, True, axis=1)
        keep |= votes | votes.T
    train = frame[keep[a, b]]
    truth = y[a[keep[a, b]]] == y[b[keep[a, b]]]
    models = [
        make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.3, class_weight="balanced", max_iter=500),
        ).fit(train[features], truth)
        for features in (BODY, FACE)
    ]
    weights = [
        {
            "view": name,
            "feature": c,
            "coefficient": w,
            "mean": m,
            "scale": s,
            "intercept": model[-1].intercept_[0],
        }
        for name, model, cols in zip(["body", "head"], models, (BODY, FACE))
        for c, w, m, s in zip(cols, model[-1].coef_[0], model[0].mean_, model[0].scale_)
    ]
    pd.DataFrame(weights).to_csv(DEST / "models.csv", index=False)
    print(
        "training",
        len(keys),
        "photos",
        len(train),
        "pairs",
        truth.sum(),
        "positive",
        flush=True,
    )
    return models


@lru_cache(maxsize=12)
def partitions(n):
    bit = np.arange(n)
    masks = ((np.arange(1, 2 ** (n - 1), dtype=np.int32)[:, None] >> bit) & 1).astype(
        bool
    )
    masks = masks[(masks.sum(axis=1) >= 2) & (masks.sum(axis=1) <= n - 2)]
    return masks, masks[:, :, None] == masks[:, None, :]


def gaps(same, values):
    inside = np.where(same, values, -np.inf)
    outside = np.where(~same, values, -np.inf).max(axis=2)
    best = inside.max(axis=2)
    second = np.partition(inside, -2, axis=2)[:, :, -2]
    stable = np.where(np.isfinite(second), second, best)
    return (stable - outside).min(axis=1), best.min(axis=1)


def proposed(ids, B, H, pose):
    masks, same = partitions(len(ids))
    gb, ib = gaps(same, B)
    gh, _ = gaps(same, H)
    _, joint = gaps(same, np.minimum(B, H))
    agreement = np.minimum(gb, gh)
    left, right = (pose[:, i] >= 0.65 for i in [0, 1])
    shared = np.zeros(len(masks), bool)
    for side in (left, right):
        shared |= masks[:, side].any(axis=1) & (~masks[:, side]).any(axis=1)
    vals = {}
    for name, score, valid in [
        ("body", gb, ib >= 0),
        ("head_body", agreement, joint >= 0),
        ("guarded", agreement, (joint >= 0) & shared),
    ]:
        ranks = np.where(valid & (score > 0), score, -np.inf)
        i = int(ranks.argmax())
        top = ranks[i]
        if np.isfinite(top) and (ranks == top).sum() == 1:
            vals[name] = (ids[masks[i]], ids[~masks[i]], top)
    return vals


def challenges(keys, centroid, meta, rng):
    # Real images with their acquisition-date and viewpoint variability; no label enters a cut.
    t = meta.identity.loc[keys].dropna()
    groups = {
        k: pd.Index(v).to_numpy() for k, v in t.groupby(t).groups.items() if len(v) >= 2
    }
    names = np.array(sorted(groups))
    centers = np.stack(
        [centroid[keys.get_indexer(groups[k])].mean(axis=0) for k in names]
    )
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    a, b = np.triu_indices(len(names), 1)
    order = np.argsort(-(centers[a] * centers[b]).sum(axis=1), kind="stable")
    cases = []
    for u, v in SHAPES:
        used = Counter()
        count = 0
        for pair in order:
            x, y = names[a[pair]], names[b[pair]]
            if used[x] >= 2 or used[y] >= 2:
                continue
            if len(groups[y]) < v and len(groups[x]) >= v:
                x, y = y, x
            if len(groups[x]) < u or len(groups[y]) < v:
                continue
            ids = np.r_[
                rng.choice(groups[x], u, replace=False),
                rng.choice(groups[y], v, replace=False),
            ]
            cases.append((f"{u}+{v}_mix_{count}", ids, "mixed", f"{u}+{v}"))
            count += 1
            used[x] += 1
            used[y] += 1
        pure = [k for k in names if len(groups[k]) >= u + v]
        for k in rng.permutation(pure)[:count]:
            cases.append(
                (
                    f"{u}+{v}_pure_{k}",
                    rng.choice(groups[k], u + v, replace=False),
                    "pure",
                    f"{u}+{v}",
                )
            )
    return cases


def words(x):
    return " ".join(map(str, sorted(x)))


def build():
    meta, parents, pop = local.parents_and_rows()
    banks = [head.inputs(), transfer.banks()]
    models = preprocess(pop, banks, meta)
    studies = []
    cuts = []
    for panel_index, (panel, photos) in enumerate(pop.items()):
        if panel == "fit":
            continue
        ids, image, pose = banks[
            int(panel in ("animals_a", "animals_b", "mixed_a", "mixed_b"))
        ]
        keys, f = head.data_for(photos, ids, image, pose)
        n = len(keys)
        B, H = [
            matrix(n, model.decision_function(f[features]))
            for model, features in zip(models, (BODY, FACE))
        ]
        pose = pose.loc[keys, ["left", "right"]].to_numpy()
        groups = []
        for col, base in [("before", "75"), ("fixed_one_day", "172")]:
            parent = parents[panel][col]
            groups.extend(
                (str(group), parts.to_numpy(), "natural", "", base)
                for group, parts in parent.groupby(parent).groups.items()
            )
        if panel != "test":
            cases = challenges(
                keys,
                image["body"][ids.get_indexer(keys)],
                meta,
                np.random.default_rng(192 + panel_index),
            )
            groups.extend(
                (case, photos, kind, shape, "local")
                for case, photos, kind, shape in cases
            )
        for group, photos, kind, shape, base in groups:
            t = meta.identity.loc[photos]
            counts = t.value_counts()
            ix = keys.get_indexer(photos)
            usable = 4 <= len(photos) <= 12 and ix.min() >= 0
            row = {
                "panel": panel,
                "base": base,
                "group": group,
                "kind": kind,
                "shape": shape,
                "ids": words(photos),
                "n": len(photos),
                "known": t.notna().sum(),
                "animals": len(counts),
                "both_repeated": sum(counts >= 2) >= 2,
                "pure_shape": len(counts) == 2 and counts.min() >= 2,
                "usable": usable,
            }
            studies.append(row)
            if not usable:
                continue
            for method, (left, right, score) in proposed(
                photos, B[np.ix_(ix, ix)], H[np.ix_(ix, ix)], pose[ix]
            ).items():
                cuts.append(
                    {
                        "panel": panel,
                        "base": base,
                        "group": group,
                        "kind": kind,
                        "shape": shape,
                        "method": method,
                        "left": words(left),
                        "right": words(right),
                        "score": score,
                    }
                )
        print(panel, "groups", len(groups), "proposals", len(cuts), flush=True)
    pd.DataFrame(studies).to_csv(DEST / "populations.csv.gz", index=False)
    pd.DataFrame(cuts).to_csv(DEST / "proposals.csv.gz", index=False)


def geometry():
    from concurrent.futures import ThreadPoolExecutor
    from itertools import combinations

    import cv2
    import torch

    cv2.setNumThreads(1)
    candidates = pd.read_csv(DEST / "proposals.csv.gz").query(
        "method in ['guarded','head_body']"
    )
    combos = set()
    for r in candidates.itertuples():
        combos.update(
            combinations(sorted(map(int, (r.left + " " + r.right).split())), 2)
        )
    population = pd.read_csv(DEST / "populations.csv.gz", dtype={"base": str})
    auditable = population[
        (population.base.isin(["75", "172"]))
        & population.usable
        & population.pure_shape
        & (population.n == population.known)
    ]
    for r in auditable.itertuples():
        combos.update(combinations(sorted(map(int, r.ids.split())), 2))
    t = pd.DataFrame(sorted(combos), columns=["a", "b"])
    old = pd.concat(
        [
            pd.read_csv(OLD / name)
            for name in ["geometry.csv.gz", "wider_geometry.csv.gz"]
        ]
    ).drop_duplicates(["a", "b"])
    res = t.merge(old, on=["a", "b"], how="left", validate="one_to_one")
    missing = res[res.anchors.isna()]
    if len(missing):
        need = np.union1d(missing.a, missing.b)
        paths = local.crop_sources()
        with np.load(OLD / "local.npz") as data:
            oldids = pd.Index(data["ids"])
            oldxy = data["points"]
            oldd = data["desc"]
            olds = data["scutes"]

        def load(k):
            if k in oldids:
                i = oldids.get_loc(k)
                return oldxy[i], oldd[i], olds[i]
            with np.load(paths[k] if k in paths else local.crop_path(k)) as data:
                return local.descriptor(data["color"], data["mask"])

        with ThreadPoolExecutor(5) as pool:
            xy, desc, sc = map(np.stack, zip(*pool.map(load, need)))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bank = torch.from_numpy(desc).to(device=device, dtype=torch.float32)
        ix = pd.Index(need)
        aa = ix.get_indexer(missing.a)
        bb = ix.get_indexer(missing.b)
        out = []
        for start in range(0, len(missing), 192):
            a, b = aa[start : start + 192], bb[start : start + 192]
            f = local.indices(torch.bmm(bank[a], bank[b].transpose(1, 2)))
            blocks = np.split(
                f[:, 1:], np.cumsum(np.bincount(f[:, 0], minlength=len(a)))[:-1]
            )
            out.extend(
                local.correspond(xy[i, k[:, 0]], xy[j, k[:, 1]], sc[i], sc[j])
                for i, j, k in zip(a, b, blocks)
            )
        res.loc[missing.index, local.GEOM] = np.asarray(out)
    assert res[local.GEOM].notna().all().all()
    res.to_csv(DEST / "geometry.csv.gz", index=False)
    print("geometry", len(t), "reused", len(t) - len(missing), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["build", "geometry", "all"])
    stage = arg.parse_args().stage
    for action in (build, geometry):
        if stage in (action.__name__, "all"):
            action()
