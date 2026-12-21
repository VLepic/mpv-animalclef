"""Find new geometrical witnesses using masked, multiscale binary keypoint descriptors."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from geometry import DEST, EXTRA, old
from study import BASES, analyze_groups, quantify, relation, sided

from experiments import visual_recaptures_eval as recapture


def extract(key, paths):
    with np.load(paths[key] if key in paths else old.crop_path(key)) as src:
        color, mask = src["color"], src["mask"]
    scale = 384 / max(mask.shape)
    shape = tuple(max(1, round(n * scale)) for n in mask.shape[::-1])
    gray = cv2.resize(
        cv2.cvtColor(color, cv2.COLOR_RGB2GRAY), shape, interpolation=cv2.INTER_LINEAR
    )
    inside = cv2.resize(mask.astype("uint8"), shape, interpolation=cv2.INTER_NEAREST)
    gray[inside == 0] = np.median(gray[inside > 0]) if inside.any() else 0
    dist = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    detector = cv2.AKAZE_create(threshold=0.0005)
    pts, desc = detector.detectAndCompute(gray, np.uint8(dist > 6))
    idx = np.argsort([-p.response for p in pts], kind="stable")[:180]
    xy = np.array([pts[i].pt for i in idx], np.float32).reshape(-1, 2) / 2
    reg = old.regions(color, mask)
    reg[:, :2] *= old.WIDTH
    return xy, desc[idx] if desc is not None else None, reg


def register(arr1, arr2):
    x, dx, sx = arr1
    y, dy, sy = arr2
    if len(x) < 5 or len(y) < 5:
        return np.zeros(len(old.GEOM))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    ab = matcher.knnMatch(dx, dy, k=2)
    ba = matcher.knnMatch(dy, dx, k=2)
    flip = {i.queryIdx: i.trainIdx for i, j in ba if i.distance < 0.8 * j.distance}
    best = [
        (i.queryIdx, i.trainIdx)
        for i, j in ab
        if i.distance < 0.8 * j.distance and flip.get(i.trainIdx) == i.queryIdx
    ]
    ix = np.array(best, int).reshape(-1, 2)
    return old.correspond(x[ix[:, 0]], y[ix[:, 1]], sx, sy)


def shortlist():
    _, _, panels = old.parents_and_rows()
    banks = [old.head.inputs(), old.transfer.banks()]
    frames = []
    for panel, photos in panels.items():
        ids, vec, pose = banks[int(panel in EXTRA)]
        selected, pairs = old.head.data_for(photos, ids, vec, pose)
        sides = sided(
            pose.left.loc[selected].to_numpy(), pose.right.loc[selected].to_numpy()
        )
        a, b = np.triu_indices(len(selected), 1)
        keep = (
            (relation(sides[a], sides[b]) == "same")
            & (pairs.body_margin >= -0.15)
            & (pairs.miew_margin >= -0.15)
        )
        ia, ib = selected.to_numpy()[a[keep]], selected.to_numpy()[b[keep]]
        frames.append(
            pd.DataFrame(
                {"a": np.minimum(ia, ib), "b": np.maximum(ia, ib), "panel": panel}
            )
        )
    return pd.concat(frames, ignore_index=True)


def build():
    cv2.setNumThreads(1)
    panels = shortlist()
    pairs = panels[["a", "b"]].drop_duplicates().sort_values(["a", "b"])
    paths = old.crop_sources()
    ids = np.union1d(pairs.a, pairs.b)
    print(
        "New binary registration", len(ids), "photos", len(pairs), "pairs", flush=True
    )
    with ThreadPoolExecutor(5) as pool:
        desc = dict(zip(ids, pool.map(lambda k: extract(k, paths), ids), strict=True))
        geom = list(
            pool.map(
                lambda p: register(desc[p[0]], desc[p[1]]),
                pairs.itertuples(index=False, name=None),
            )
        )
    pairs[old.GEOM] = np.stack(geom)
    p = panels.merge(pairs, validate="many_to_one")
    p.to_csv(DEST / "akaze_geometry.csv.gz", index=False)
    return p


def evaluate(edges):
    meta, parents, _ = old.parents_and_rows()
    sift = pd.read_csv(DEST / "witnesses.csv.gz").query("witness").copy()
    a, b = sift.a.copy(), sift.b.copy()
    sift["a"], sift["b"] = np.minimum(a, b), np.maximum(a, b)
    akaze = edges[
        (edges.anchors >= 5) & (edges.scutes >= 2) & (edges.advantage > 0)
    ].copy()
    strict = pd.read_csv(
        old.DEST.parent / "194_visual_recaptures/turtle_matches.csv"
    ).query("strict")
    results, chosen, pair_stats = [], [], []
    for panel, source in parents.items():
        a = akaze[akaze.panel.eq(panel)][["a", "b"]]
        s = sift[sift.panel.eq(panel)][["a", "b"]]
        _, clean, ambiguous, _, _ = recapture.evidence(source, strict)
        for method, rows in [
            ("akaze", a),
            ("union", pd.concat([a, s]).drop_duplicates()),
        ]:
            rows = rows.copy()
            left, right = (
                meta.identity.loc[rows.a].to_numpy(),
                meta.identity.loc[rows.b].to_numpy(),
            )
            known = pd.notna(left) & pd.notna(right)
            rows["correct"] = np.where(known, (left == right).astype(float), np.nan)
            rows["same_day"] = (
                meta.date.loc[rows.a].to_numpy() == meta.date.loc[rows.b].to_numpy()
            )
            rows["witness"] = True
            for col, base in BASES.items():
                parent = source[col]
                opts = analyze_groups(parent, rows, clean, ambiguous, meta)
                cross = parent.loc[rows.a].to_numpy() != parent.loc[rows.b].to_numpy()
                pair_stats.append(
                    {
                        "panel": panel,
                        "base": base,
                        "method": method,
                        "tested": len(edges[edges.panel.eq(panel)]),
                        "edges": len(rows),
                        "known": int(known.sum()),
                        "correct": int(rows.correct.sum()),
                        "external": int(cross.sum()),
                        "external_known": int(known[cross].sum()),
                        "external_correct": int(rows.correct[cross].sum()),
                    }
                )
                if len(opts):
                    chosen.append(opts.assign(panel=panel, base=base, method=method))
                for rule in ["days", "photos"]:
                    _, r = quantify(parent, meta.identity.loc[source.index], opts, rule)
                    results.append(
                        {
                            "panel": panel,
                            "base": base,
                            "method": method,
                            "rule": rule,
                            **r,
                        }
                    )
    pd.DataFrame(results).to_csv(DEST / "akaze_results.csv", index=False)
    pd.DataFrame(pair_stats).to_csv(DEST / "akaze_coverage.csv", index=False)
    if chosen:
        pd.concat(chosen, ignore_index=True).to_csv(
            DEST / "akaze_options.csv.gz", index=False
        )


if __name__ == "__main__":
    evaluate(build())
