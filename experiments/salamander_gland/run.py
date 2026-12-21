"""Train the verifier, calibrate abstention and evaluate cluster merges on held-out identities."""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lynx_patch_matching.run import merge
from experiments.salamander_crossview_miew.evaluate import (
    archived_score,
    cutoff,
    shortlist,
)
from experiments.salamander_crossview_miew.train import PREV, rows_for_run
from experiments.salamander_gland.local import OUT, compare, indexed, texture
from experiments.salamander_unordered.run import count_pairs

LOCAL = [
    "inliers",
    "weighted",
    "min_fraction",
    "max_fraction",
    "shape_dice",
    "neck_dice",
    "aspect_difference",
    "visibility",
]
TEXTURE = ["mutual_sift", "affine_sift", "gland_sift", "log_spread"]
SPEC = {
    "global": ["global"],
    "gland": ["global", *[c for c in LOCAL if c != "neck_dice"]],
    "gland_neck": ["global", *LOCAL],
    "gland_neck_augmented": ["global", *LOCAL],
    "local_only": [*LOCAL, *TEXTURE],
    "texture": ["global", *TEXTURE],
    "full": ["global", *LOCAL, *TEXTURE],
}


def build(rows, sim, role, features, indices):
    idx = np.flatnonzero(rows.role == role)
    g = rows.iloc[idx].reset_index(drop=True)
    s = sim[np.ix_(idx, idx)]
    all_pairs = shortlist(s, s, g.orientation.to_numpy(), 6).query("cross")
    y = g.identity.to_numpy()
    same = y[all_pairs.i] == y[all_pairs.j]
    # During fitting add real cross-view examples missed by retrieval.
    pairs = all_pairs[all_pairs.candidate | (same & (role == "fit"))]
    top = np.where(g.orientation.to_numpy()[pairs.i] == "top", pairs.i, pairs.j)
    right = np.where(top == pairs.i, pairs.j, pairs.i)
    tid = g.image_id.to_numpy()[top]
    rid = g.image_id.to_numpy()[right]
    values = [
        np.r_[
            compare(features[a], features[b], indices[a], indices[b]),
            texture(features[a], features[b]),
        ]
        for a, b in zip(tid, rid, strict=True)
    ]
    frame = pd.DataFrame(values, columns=[*LOCAL, *TEXTURE])
    frame["global"] = s[top, right]
    frame = frame.assign(
        top=tid,
        right=rid,
        i=top,
        j=right,
        same=y[top] == y[right],
        candidate=pairs.candidate.to_numpy(),
    )
    return frame


def visible(f, name):
    if name == "global":
        return np.ones(len(f), bool)
    if name == "texture":
        return f.mutual_sift > 0
    if name in ("full", "local_only"):
        return (f.inliers > 0) | (f.mutual_sift > 0)
    return f.inliers > 0


def run():
    import cv2

    cv2.setNumThreads(1)
    with (OUT / "features.pkl").open("rb") as f:
        features = pickle.load(f)
    rows = rows_for_run()
    path = OUT / "pairs.csv"
    if path.exists() and set(TEXTURE) <= set(pd.read_csv(path, nrows=0)):
        df = pd.read_csv(path)
    else:
        sim = archived_score(rows)
        indices = {k: indexed(v) for k, v in features.items()}
        frames = []
        for role in ("fit", "cal", "eval"):
            print("pairs", role, flush=True)
            frames.append(build(rows, sim, role, features, indices).assign(role=role))
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(path, index=False)
    fit = df.query("role=='fit'")
    cal = df.query("role=='cal'").copy()
    ev = df.query("role=='eval'").copy()
    report = {
        "splits": {
            k: {
                "pairs": len(f),
                "positives": int(f.same.sum()),
                "usable": int(f.inliers.gt(0).sum()),
            }
            for k, f in df.groupby("role")
        }
    }
    hold = rows[rows.role == "eval"]
    base = (
        pd.read_csv(PREV / "holdout.csv")
        .set_index("image_id")
        .loc[hold.image_id, "split_veto"]
        .to_numpy()
    )
    y = hold.identity.to_numpy()
    report["baseline"] = count_pairs(y, base)
    residual = ev[base[ev.i] != base[ev.j]].copy()
    empty = set(hold.loc[hold.orientation == "top", "image_id"]) - set(
        residual.loc[residual.same, "top"]
    )
    report.update(
        residual_pairs=len(residual),
        residual_pos=int(residual.same.sum()),
        empty_queries=len(empty),
    )
    results = []
    edges = []
    forced = []
    for name, cols in SPEC.items():
        valid = visible(fit, name) & (
            fit.candidate | (name in ("gland_neck_augmented", "local_only"))
        )
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)
        )
        model.fit(fit.loc[valid, cols], fit.loc[valid, "same"])
        for f in (cal, ev, residual):
            f["score"] = model.predict_proba(f[cols])[:, 1]
            f.loc[~visible(f, name), "score"] = -1.0
        topcal = (
            cal[cal.score >= 0]
            .sort_values("score", ascending=False, kind="stable")
            .drop_duplicates("top")
        )
        cut = cutoff(topcal)
        topeval = (
            residual[residual.score >= 0]
            .sort_values("score", ascending=False, kind="stable")
            .drop_duplicates("top")
        )
        topfive = topeval.head(5)
        forced.append(topfive.assign(method=name, empty_query=topfive.top.isin(empty)))
        stress = count_pairs(y, merge(base, topfive, "score", -np.inf))
        accept = topeval[topeval.score >= cut]
        pred = merge(base, accept, "score", cut)
        metrics = count_pairs(y, pred)
        calok = topcal[topcal.score >= cut]
        results.append(
            {
                "method": name,
                "threshold": float(cut) if np.isfinite(cut) else None,
                "cal_AP": average_precision_score(cal.same, cal.score),
                "cal_accepted": len(calok),
                "cal_five_correct_edges": int(topcal.head(5).same.sum()),
                "cal_correct": int(calok.same.sum()),
                "eval_AP": average_precision_score(residual.same, residual.score),
                "top1_correct": int(topeval.same.sum()),
                "accepted": len(accept),
                "correct_edges": int(accept.same.sum()),
                "false_empty_queries": int(accept.top.isin(empty).sum()),
                "five_correct_edges": int(topfive.same.sum()),
                "five_empty_queries": int(topfive.top.isin(empty).sum()),
                "five_ari": stress["ari"],
                "five_added_tp": stress["tp"] - report["baseline"]["tp"],
                "five_added_fp": stress["fp"] - report["baseline"]["fp"],
                **metrics,
            }
        )
        edges.append(accept.assign(method=name))
        ev[name + "_score"] = ev.score
        if name == "full":
            pd.DataFrame(
                {"image_id": hold.image_id, "base": base, "pred": pred, "identity": y}
            ).to_csv(OUT / "clusters.csv", index=False)
    pd.concat(forced, ignore_index=True).to_csv(OUT / "top_five.csv", index=False)
    report["models"] = results
    # Previous visual audit is used only after calibration and scoring.
    key = pd.read_csv(OUT.parent / "salamander_crossview_review/key.csv")
    lookup = ev.set_index(["top", "right"])
    positives = [(r.top, getattr(r, r.truth)) for r in key.itertuples()]
    negatives = [(r.top, r.B if r.truth == "A" else r.A) for r in key.itertuples()]
    audit = key[["case", "top"]].copy()
    for name in SPEC:
        pos = lookup.loc[positives, name + "_score"].to_numpy()
        neg = lookup.loc[negatives, name + "_score"].to_numpy()
        audit[name] = np.where(
            pos > neg, "correct", np.where(pos < neg, "wrong", "tie")
        )
    audit.to_csv(OUT / "audit19.csv", index=False)
    pd.concat(edges, ignore_index=True).to_csv(OUT / "accepted.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
