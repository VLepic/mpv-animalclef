"""Recompute the frozen candidate-set experiment with the new dorsal detector."""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lynx_patch_matching.run import merge
from experiments.salamander_astra_checks.detector.detector import locate
from experiments.salamander_astra_checks.prepare import OUT
from experiments.salamander_crossview_miew.evaluate import cutoff
from experiments.salamander_gland.local import OUT as GLAND
from experiments.salamander_gland.local import compare, indexed
from experiments.salamander_gland.run import LOCAL, SPEC
from experiments.salamander_unordered.run import count_pairs


def feature(idx):
    cv2.setNumThreads(1)
    return idx, locate(idx)


def main():
    cols = SPEC["gland"]
    df = pd.read_csv(GLAND / "pairs.csv").query("candidate").reset_index(drop=True)
    with (GLAND / "features.pkl").open("rb") as f:
        original = pickle.load(f)
    with ProcessPoolExecutor(5) as pool:
        dorsal = dict(pool.map(feature, df.top.unique(), chunksize=4))
    old_indices = {i: indexed(original[i]) for i in df.right.unique()}
    new_indices = {i: indexed(v) for i, v in dorsal.items()}
    values = [
        compare(dorsal[a], original[b], new_indices[a], old_indices[b])
        for a, b in zip(df.top, df.right, strict=True)
    ]
    old = df.copy()
    df[LOCAL] = np.array(values)
    hold = pd.read_csv(GLAND / "clusters.csv")
    base = hold.base.to_numpy()
    summaries = []
    for name, frame in (("previous", old), ("updated", df)):
        fit = frame.query("role=='fit' and inliers>0")
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)
        ).fit(fit[cols], fit.same)
        frame["score"] = model.predict_proba(frame[cols])[:, 1]
        frame.loc[frame.inliers == 0, "score"] = -1.0
        cal = frame.query("role=='cal'").sort_values(
            "score", ascending=False, kind="stable"
        )
        threshold = cutoff(cal[cal.score >= 0].drop_duplicates("top"))
        if name == "updated":
            scaler, clf = model.steps[0][1], model.steps[1][1]
            config = {
                "features": cols,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "weights": clf.coef_[0].tolist(),
                "intercept": float(clf.intercept_[0]),
                "cutoff": float(threshold),
                "cal_accepted": int(
                    (
                        cal[cal.score >= 0].drop_duplicates("top").score >= threshold
                    ).sum()
                ),
            }
            (OUT / "updated_model.json").write_text(json.dumps(config, indent=2) + "\n")
        ev = frame.query("role=='eval'")
        ev = ev[base[ev.i] != base[ev.j]].sort_values(
            "score", ascending=False, kind="stable"
        )
        queries = ev[ev.score >= 0].drop_duplicates("top")
        for method, result in (
            ("top5", queries.head(5)),
            ("calibrated", queries[queries.score >= threshold]),
        ):
            pred = merge(base, result, "score", -np.inf)
            summaries.append(
                {
                    "detector": name,
                    "selection": method,
                    "cal_ap": average_precision_score(cal.same, cal.score),
                    "eval_ap": average_precision_score(ev.same, ev.score),
                    "accepted": len(result),
                    "correct": int(result.same.sum()),
                    "ari": count_pairs(hold.identity.to_numpy(), pred)["ari"],
                }
            )
            if method == "top5":
                result[["top", "right", "score", "same"]].to_csv(
                    OUT / f"top5_{name}.csv", index=False
                )
    pd.DataFrame(summaries).to_csv(OUT / "rerank.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
