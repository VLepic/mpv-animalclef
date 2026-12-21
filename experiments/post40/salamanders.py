"""Audit a same-view cluster by body registration and overlap of yellow pigment."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import ROOT

OUT = Path(__file__).resolve().parent / "salamanders"
OLD = ROOT / "experiments/spot_segmentation/runs/hsu_spot_evidence"
ABL = ROOT / "outputs/salamander_ablation"
SEG = ABL / "processed/c2f9213b56caba0e"
SIZE = 224
RECORDS = {
    int(r["image_id"]): r for r in json.loads((SEG / "records.json").read_text())
}


@lru_cache(maxsize=400)
def photo(i):
    r = RECORDS[i]
    body = cv2.imread(str(SEG / r["rgb_path"]))
    x, y, u, v = r["crop_box"]
    mask = cv2.imread(str(SEG / r["mask_path"]), 0)[y:v, x:u]
    spot = cv2.imread(str(SEG / r["spot_path"]), 0)
    # Map the major body axis to horizontal; its sign is tested in both directions.
    small = cv2.resize(
        mask,
        (max(2, mask.shape[1] // 4), max(2, mask.shape[0] // 4)),
        interpolation=cv2.INTER_NEAREST,
    )
    yy, xx = np.where(small > 0)
    pts = np.column_stack(
        (xx * mask.shape[1] / small.shape[1], yy * mask.shape[0] / small.shape[0])
    )
    center = pts.mean(axis=0)
    _, axe = np.linalg.eigh(np.cov(pts.T))
    axis = axe[:, -1]
    scale = 185 / max(2, np.ptp((pts - center) @ axis))
    rot = np.array([axis, [-axis[1], axis[0]]]) * scale
    mat = np.column_stack((rot, np.array([SIZE / 2, SIZE / 2]) - rot @ center))

    def warp(img, flag):
        return cv2.warpAffine(img, mat, (SIZE, SIZE), flags=flag)

    rgb = warp(body, cv2.INTER_AREA)
    m = warp(mask, cv2.INTER_NEAREST)
    s = warp(spot, cv2.INTER_NEAREST)
    safe = cv2.erode(m, np.ones((3, 3), np.uint8))
    kp, d = cv2.SIFT_create(nfeatures=180, contrastThreshold=0.012).detectAndCompute(
        cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), safe
    )
    xy = np.float32([p.pt for p in kp]).reshape(-1, 2)
    return rgb, m, s, xy, d


def alignment(a, b):
    _, m0, s0, x, d = photo(a)
    _, m1, s1, y, e = photo(b)
    transforms = [
        ("axis", np.float32([[1, 0, 0], [0, 1, 0]])),
        ("axis180", np.float32([[-1, 0, SIZE - 1], [0, -1, SIZE - 1]])),
    ]
    n = 0
    if min(len(x), len(y)) >= 4:
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(d, e, k=2)
        back = bf.match(e, d)
        pairs = [
            (p.queryIdx, p.trainIdx)
            for p, q in matches
            if p.distance < 0.8 * q.distance and back[p.trainIdx].trainIdx == p.queryIdx
        ]
        if len(pairs) >= 4:
            i, j = np.array(pairs).T
            mat, mask = cv2.estimateAffinePartial2D(x[i], y[j], ransacReprojThreshold=4)
            if mat is not None and 0.65 < np.linalg.norm(mat[:, 0]) < 1.5:
                valid = mask.ravel().astype(bool)
                if (
                    valid.sum() >= 4
                    and min(
                        cv2.contourArea(cv2.convexHull(z))
                        for z in (x[i][valid], y[j][valid])
                    )
                    > 55
                ):
                    n = int(valid.sum())
                    transforms.append(("sift", mat))
    best = (-1.0, 0.0, None, None)
    for name, mat in transforms:
        mw = cv2.warpAffine(m0, mat, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0
        common = mw & (m1 > 0)
        iou = common.sum() / max(1, (mw | (m1 > 0)).sum())
        if iou < 0.55:
            continue
        # Both the intersection and the denominator use the common visible body.
        sw = (
            cv2.warpAffine(s0, mat, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0
        ) & common
        sb = (s1 > 0) & common
        if min(sw.sum(), sb.sum()) < 30:
            continue
        dice = 2 * (sw & sb).sum() / (sw.sum() + sb.sum())
        if dice > best[0]:
            best = (float(dice), float(iou), name, mat)
    return best, n


def enrich(frame):
    values = []
    for f in frame.itertuples():
        (dice, iou, method, _), n = alignment(f.image_a, f.image_b)
        values.append((dice, iou, method, n))
    out = frame.copy()
    out[["dice", "iou", "alignment", "sift_inliers"]] = pd.DataFrame(
        values, index=out.index
    )
    return out


def separate(rows, frame, old, cutoff, spot_threshold, dlabel):
    new = rows[old].astype(str).copy()
    for label, g in rows.groupby(old):
        if len(g) < 2 or not g.orientation.eq("top").all():
            continue
        ids = g.image_id.tolist()
        links = frame[frame.image_a.isin(ids) & frame.image_b.isin(ids)].copy()
        assert len(links) == len(ids) * (len(ids) - 1) // 2
        blocked = set()
        for f in links.itertuples():
            if (
                0 <= f.dice < cutoff
                and f.spots_comparable
                and f.spot < spot_threshold
                and f.method_d < 24
                and dlabel[f.image_a] != dlabel[f.image_b]
            ):
                blocked.add(frozenset((f.image_a, f.image_b)))
        if not blocked:
            continue
        groups = {i: {i} for i in ids}
        links["protected"] = [
            dlabel[a] == dlabel[b] for a, b in zip(links.image_a, links.image_b)
        ]
        for f in links.sort_values(
            ["protected", "method_d", "dice", "spot"], ascending=False, kind="stable"
        ).itertuples():
            a, b = groups[f.image_a], groups[f.image_b]
            if a is b or any(frozenset((u, v)) in blocked for u in a for v in b):
                continue
            merged = a | b
            for u in merged:
                groups[u] = merged
        for ix, i in zip(g.index, ids):
            new.loc[ix] = f"{label}_{min(groups[i])}"
    return new


def tiles(giant, frame):
    big = giant.sort_values(["proposal", "image_id"])
    cells = []
    for r in big.itertuples():
        img = cv2.resize(photo(r.image_id)[0], (128, 128))
        groups = big.proposal.drop_duplicates().tolist()
        cv2.putText(
            img,
            f"{r.image_id}  g{groups.index(r.proposal) + 1}",
            (3, 16),
            0,
            0.44,
            (240, 240, 240),
            1,
        )
        cells.append(img)
    while len(cells) % 7:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(
        str(OUT / "cluster52.jpg"),
        np.vstack([np.hstack(cells[i : i + 7]) for i in range(0, len(cells), 7)]),
    )
    group = big.set_index("image_id").proposal
    f = frame[frame.image_a.isin(group.index) & frame.image_b.isin(group.index)].copy()
    f["across"] = f.image_a.map(group) != f.image_b.map(group)
    sample = pd.concat(
        [
            f.nlargest(2, "method_d"),
            f[f.across].nlargest(2, "dice"),
            f[f.across].nsmallest(2, "method_d"),
            f[f.dice >= 0].nsmallest(2, "dice"),
        ]
    ).drop_duplicates(["image_a", "image_b"])
    panels = []
    for q in sample.itertuples():
        a, b = q.image_a, q.image_b
        (_, _, _, mat), _ = alignment(a, b)
        raw, _m, s, *_ = photo(a)
        target, _, t, *_ = photo(b)
        if mat is not None:
            raw = cv2.warpAffine(raw, mat, (SIZE, SIZE))
            s = cv2.warpAffine(s, mat, (SIZE, SIZE))
        overlay = np.dstack([s, t, s]) if mat is not None else np.zeros_like(raw)
        bar = np.zeros((22, SIZE * 3, 3), np.uint8)
        cv2.putText(
            bar,
            f"{a}/{b}   D={q.method_d:.0f}   Dice={q.dice:.2f}   spot={q.spot:.2f}   across={int(q.across)}",
            (3, 16),
            0,
            0.47,
            (250, 250, 250),
            1,
        )
        panels.append(np.vstack([bar, np.hstack([raw, target, overlay])]))
    for i in range(0, len(panels), 4):
        cv2.imwrite(str(OUT / f"align_{i // 4 + 1}.jpg"), np.vstack(panels[i : i + 4]))


def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(41)
    h = pd.read_csv(OLD / "holdout_partitions.csv")
    c = pd.read_csv(OLD / "competition/salamander_partitions.csv")
    archived = pd.read_csv(OLD / "pairs.csv")
    meta = pd.read_csv(ABL / "input_rows.csv").set_index("image_id")
    t = archived[(archived.role == "tuning") & (archived.view == "top")].copy()
    t = t[
        ~t.image_a.map(meta.identity).isin(h.identity)
        & ~t.image_b.map(meta.identity).isin(h.identity)
    ]
    t = enrich(
        pd.concat(
            [
                t[t.truth],
                t[~t.truth].nlargest(100, "method_d"),
                t[~t.truth].sample(min(100, (~t.truth).sum()), random_state=41),
            ]
        ).drop_duplicates(["image_a", "image_b"])
    )
    pos = t.loc[t.truth & (t.dice >= 0), "dice"]
    assert len(pos) >= 10
    cutoff = float(np.quantile(pos, 0.05))
    spot = json.loads((OLD / "competition/submission_manifest.json").read_text())[
        "tuning_thresholds"
    ]["top"]
    t.to_csv(OUT / "calibration.csv", index=False)
    report = {
        "positive_calibration": len(pos),
        "dice_cutoff": cutoff,
        "spot_cutoff": spot,
    }
    for role, rows, key, p, ds in [
        (
            "holdout",
            h,
            "split_spot",
            archived[archived.role == "holdout"],
            ABL / "D_spots_local_holdout.csv",
        ),
        (
            "test",
            c,
            "cluster",
            pd.read_csv(OLD / "competition/pair_evidence.csv"),
            ABL / "competition_inference/salamander_predictions.csv",
        ),
    ]:
        labels = rows.set_index("image_id")[key]
        p = p[(p.view == "top") & (p.image_a.map(labels) == p.image_b.map(labels))]
        features = enrich(p)
        d = pd.read_csv(ds).set_index("image_id").cluster
        rows = rows.copy()
        rows["proposal"] = separate(rows, features, key, cutoff, spot, d)
        old = rows[key].to_numpy()
        new = rows.proposal.to_numpy()
        a, b = np.where(np.triu((old[:, None] == old) & (new[:, None] != new), 1))
        info = {
            "removed": len(a),
            "base_groups": len(set(old)),
            "new_groups": len(set(new)),
        }
        if role == "holdout":
            ids = rows.identity.to_numpy()
            info.update(
                base_ari=adjusted_rand_score(ids, old),
                ari=adjusted_rand_score(ids, new),
                removed_tp=int((ids[a] == ids[b]).sum()),
                removed_fp=int((ids[a] != ids[b]).sum()),
            )
            pure = rows.groupby(key).filter(
                lambda g: (
                    len(g) > 1
                    and g.identity.nunique() == 1
                    and g.orientation.eq("top").all()
                )
            )
            info.update(
                pure_top_groups=pure[key].nunique(),
                pure_top_split=int((pure.groupby(key).proposal.nunique() > 1).sum()),
            )
        else:
            big = rows[rows[key] == labels.value_counts().index[0]]
            info["giant_sizes"] = big.proposal.value_counts().tolist()
            tiles(big, features)
        features.to_csv(OUT / f"{role}_pairs.csv", index=False)
        rows.to_csv(OUT / f"{role}_groups.csv", index=False)
        report[role] = info
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
