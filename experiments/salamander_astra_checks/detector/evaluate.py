"""Recompute all four variants from images and score frozen manual references."""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from . import blind, detector
from .reference import known_targets
from .sample import OUT, draw


def verify_lock(name):
    digest, fname = (OUT / name).read_text().split()
    assert hashlib.sha256((OUT / fname).read_bytes()).hexdigest() == digest


def fresh_targets():
    sample = pd.read_csv(OUT / "sample.csv")
    pd.testing.assert_frame_equal(sample, draw())
    focus = pd.read_csv(OUT / "focus.csv")
    marks = pd.read_csv(OUT / "marks.csv")
    assert set(sample.image_id) == set(marks.image_id) == set(focus.image_id)
    assert len(sample) == sample.identity.nunique() == 16
    rows = []
    for r in (
        sample.merge(focus, validate="1:1")
        .merge(marks, on="image_id", suffixes=("_focus", ""), validate="1:1")
        .itertuples()
    ):
        mat = blind.transform(blind.photo(r), np.array([r.x_focus, r.y_focus]))
        inv = cv2.invertAffineTransform(mat)
        cx, cy = inv @ [r.x, r.y, 1]
        length = np.hypot(r.x1 - r.x2, r.y1 - r.y2) / mat[0, 0]
        rows.append((r.image_id, r.identity, cx, cy, length, bool(r.readable)))
    return pd.DataFrame(
        rows, columns=["image_id", "identity", "cx", "cy", "length", "readable"]
    )


def same(a, b, key):
    if a is None or b is None:
        return a is b
    return np.array_equal(a[key], b[key])


def audit_board(results, fresh):
    sample = pd.read_csv(OUT / "sample.csv").merge(fresh, validate="1:1")
    cells = []
    for r in sample.itertuples():
        im = blind.photo(r)
        scale = 90 / r.length
        mat = np.column_stack(
            (scale * np.eye(2), [130 - scale * r.cx, 112 - scale * r.cy])
        )
        tile = cv2.warpAffine(im, mat, (260, 225))
        cv2.circle(tile, (130, 112), round(90 / 4), (50, 240, 50), 2)
        for method, color, style in [
            ("baseline", (20, 20, 255), cv2.MARKER_TILTED_CROSS),
            ("combined", (255, 215, 0), cv2.MARKER_CROSS),
        ]:
            row = results.loc[(r.image_id, method)]
            if np.isfinite(row.pred_x):
                pt = np.rint(mat @ [row.pred_x, row.pred_y, 1]).astype(int)
                cv2.drawMarker(tile, pt, color, style, 16, 2)
        cv2.putText(tile, str(r.image_id), (4, 18), 0, 0.58, (255, 255, 255), 2)
        cells.append(tile)
    cv2.imwrite(
        str(OUT / "fresh_audit.jpg"),
        np.vstack([np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)]),
    )


def main():
    cv2.setNumThreads(1)
    verify_lock("detector.sha256")
    verify_lock("marks.sha256")
    known = known_targets().assign(readable=True)
    fresh = fresh_targets()
    assert len(known) == 13 and not set(known.identity) & set(fresh.identity)
    targets = pd.concat(
        [known.assign(dataset="known"), fresh.assign(dataset="fresh")],
        ignore_index=True,
    )
    targets.to_csv(OUT / "references.csv", index=False)
    rows = []
    for r in targets.itertuples():
        old = detector.local.locate(r.image_id, "top")
        for name, flags in [
            ("baseline", None),
            ("head", {"robust": False}),
            ("robust", {"head": False}),
            ("combined", {}),
        ]:
            feat = old if flags is None else detector.locate(r.image_id, **flags)
            px, py = feat["center"] if feat else (np.nan, np.nan)
            err = np.hypot(px - r.cx, py - r.cy) / r.length if r.readable else np.nan
            row = {
                "dataset": r.dataset,
                "image_id": r.image_id,
                "method": name,
                "pred_x": px,
                "pred_y": py,
                "error_lengths": err,
                "readable": r.readable,
                "hit": bool(err <= 0.25),
                "mode": feat.get("mode", "exp52") if feat else "none",
            }
            for key in ["dots", "span", "shape", "neck", "points", "descriptors"]:
                row[key + "_changed"] = not same(old, feat, key)
            rows.append(row)
    result = pd.DataFrame(rows)
    old_known = (
        pd.read_csv(detector.local.OUT / "location.csv")
        .query("view=='top'")
        .set_index("image_id")
    )
    replay = (
        result.query("dataset=='known' and method=='baseline'")
        .set_index("image_id")
        .loc[old_known.index]
    )
    np.testing.assert_allclose(replay.error_lengths, old_known.error_lengths, atol=1e-6)
    assert (replay.hit == old_known.hit).all()
    summary = {}
    for name, group in result.groupby("dataset"):
        base = group.query("method=='baseline' and readable").set_index("image_id")
        methods = {}
        for method, variant in group.groupby("method"):
            variant = variant.query("readable").set_index("image_id").loc[base.index]
            methods[method] = {
                "hits": int(variant.hit.sum()),
                "scored": len(variant),
                "median_error_lengths": float(variant.error_lengths.median()),
                "missing_prediction": int(variant.error_lengths.isna().sum()),
                "fixes": variant.index[variant.hit & ~base.hit].tolist(),
                "regressions": variant.index[base.hit & ~variant.hit].tolist(),
                "misses": variant.index[~variant.hit].tolist(),
                "changed_from_exp52": {
                    key: int(variant[key + "_changed"].sum())
                    for key in [
                        "dots",
                        "span",
                        "shape",
                        "neck",
                        "points",
                        "descriptors",
                    ]
                },
            }
        summary[name] = methods
    result.to_csv(OUT / "results.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    audit_board(result.set_index(["image_id", "method"]), fresh)
    print(result.groupby(["dataset", "method"]).hit.agg(["sum", "count"]))


if __name__ == "__main__":
    main()
