"""Count production review panels on the 689 hidden test photos, using the frozen calibrated cutoff."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.hsu_reproduction.data import DATA, SALAMANDER
from experiments.salamander_astra_checks.detector.detector import locate
from experiments.salamander_astra_checks.prepare import OUT
from experiments.salamander_crossview_miew.evaluate import shortlist
from experiments.salamander_crossview_miew.train import PREV
from experiments.salamander_gland.local import compare, indexed
from experiments.salamander_gland.run import LOCAL
from experiments.salamander_order.run import similarity


def extract(item):
    cv2.setNumThreads(1)
    i, v = item
    return i, locate(i, v)


def main():
    rows = (
        pd.read_csv(DATA / "metadata.csv")
        .loc[lambda f: f.dataset.eq(SALAMANDER)]
        .reset_index(drop=True)
    )
    idx = pd.Index(rows.image_id)
    test = (
        pd.read_csv(PREV / "split.csv")
        .query("role=='test'")
        .sort_values("source_sha256")
        .merge(rows, on="image_id", validate="one_to_one")
    )
    assert len(test) == 689 and test.source_sha256.is_monotonic_increasing
    ix = idx.get_indexer(test.image_id)
    sim = similarity(rows)[np.ix_(ix, ix)]
    edges = shortlist(sim, sim, test.orientation.to_numpy(), 6).query(
        "candidate and cross"
    )
    base = (
        pd.read_csv(PREV / "submission_unordered_spots.csv")
        .set_index("image_id")
        .loc[test.image_id, "cluster"]
        .to_numpy()
    )
    edges = edges[base[edges.i] != base[edges.j]]
    top = np.where(test.orientation.to_numpy()[edges.i] == "top", edges.i, edges.j)
    right = np.where(top == edges.i, edges.j, edges.i)
    top_id, right_id = test.image_id.to_numpy()[top], test.image_id.to_numpy()[right]
    need = test[test.image_id.isin(np.r_[top_id, right_id])]
    with ProcessPoolExecutor(5) as pool:
        feats = dict(
            pool.map(extract, zip(need.image_id, need.orientation), chunksize=4)
        )
    indices = {k: indexed(v) for k, v in feats.items()}
    values = [
        compare(feats[a], feats[b], indices[a], indices[b])
        for a, b in zip(top_id, right_id, strict=True)
    ]
    df = pd.DataFrame(values, columns=LOCAL)
    df["global"] = sim[top, right]
    cfg = json.loads((OUT / "updated_model.json").read_text())
    df["score"] = expit(
        (df[cfg["features"]].to_numpy() - cfg["mean"]) / cfg["scale"] @ cfg["weights"]
        + cfg["intercept"]
    )
    a = pd.Series(base).map(pd.Series(base).value_counts()).to_numpy()
    df = df.assign(
        top=top_id, right=right_id, extra_possible=(a[top] > 1) | (a[right] > 1)
    )
    ranked = (
        df.query("inliers>0")
        .sort_values("score", ascending=False, kind="stable")
        .drop_duplicates("top")
    )
    selected = ranked[ranked.score >= cfg["cutoff"]]
    selected[["top", "right", "score", "extra_possible"]].to_csv(
        OUT / "test_review_queue.csv", index=False
    )
    out = {
        "images": len(test),
        "edges": len(edges),
        "proposals": len(selected),
        "with_extra": int(selected.extra_possible.sum()),
        "cutoff": cfg["cutoff"],
    }
    (OUT / "test_load.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
