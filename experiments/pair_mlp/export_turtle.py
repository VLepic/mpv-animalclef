"""Apply the frozen LR_B once on top of submission 58823759."""

import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments.hsu_reproduction.data import TURTLE, splits
from experiments.lynx_patch_matching.run import merge
from experiments.pair_mlp.features import PREVIOUS, RUN, SEED, SEG, build
from experiments.pair_mlp.fit import input_matrix


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    torch.set_num_threads(1)
    path = RUN / TURTLE
    dest = path / "test"
    previous = PREVIOUS / "competition_turtle"
    source = previous / "submission_turtle_hardnet6.csv"
    receipt = json.loads((previous / "kaggle_result.json").read_text())
    assert (
        receipt["submission_id"] == 58823759
        and hashlib.sha256(source.read_bytes()).hexdigest()
        == receipt["submission_sha256"]
    )
    base = pd.read_csv(source, dtype=str)
    _, sample, views = splits()
    rows = views[TURTLE]["test"].reset_index(drop=True).assign(idx=lambda df: df.index)
    assert (
        base.image_id.tolist() == sample.image_id.tolist()
        and base.columns.tolist() == sample.columns.tolist()
        and base.image_id.is_unique
    )
    model = joblib.load(path / "preprocessing_lr_B.joblib")
    threshold = json.loads((path / "metrics.json").read_text())["metrics"]["LR_B"][
        "threshold"
    ]

    def predict(role, photos, pairs):
        x = input_matrix(TURTLE, role, "B", photos, pairs, model["pca"])
        scores = model["logistic"].decision_function(
            model["scaler"].transform(x).clip(-8, 8)
        )
        assert np.isfinite(scores).all()
        return scores

    held = pd.read_csv(
        path / "holdout/scores.csv", dtype={"image_a": str, "image_b": str}
    )
    held_rows = pd.read_csv(path / "holdout/images.csv", dtype={"image_id": str})
    check = pd.read_csv(path / "partitions.csv")
    held["score"] = predict("holdout", held_rows, held)
    np.testing.assert_allclose(held.score, held.score_LR_B, rtol=1e-8, atol=1e-8)
    assert np.array_equal(
        merge(check.hardnet_reference.to_numpy(), held, "score", threshold),
        check.second_LR_B,
    )
    print("Holdout validated", flush=True)
    records = {
        r["image_id"]: r for r in json.loads((SEG[TURTLE] / "records.json").read_text())
    }
    build(TURTLE, "test", rows, HardNet().cuda().eval(), records)
    f = pd.read_csv(dest / "features.csv", dtype={"image_a": str, "image_b": str})
    previous_pairs = pd.read_csv(
        previous / "pairs.csv", dtype={"image_a": str, "image_b": str}
    )
    assert np.array_equal(
        f[["image_a", "image_b", "patch6"]],
        previous_pairs[["image_a", "image_b", "patch6"]],
    )
    f["score"] = predict("test", rows, f)
    out = base.set_index("image_id").copy()
    old = out.loc[rows.image_id, "cluster"].to_numpy()
    new = merge(old, f, "score", threshold)
    out.loc[rows.image_id, "cluster"] = new
    out = out.reset_index()
    other = ~base.image_id.isin(rows.image_id)
    assert (
        out.loc[other].equals(base.loc[other])
        and out.image_id.tolist() == sample.image_id.tolist()
        and not out.isna().any().any()
    )
    submission = dest / "submission_turtle_lr_b.csv"
    out.to_csv(submission, index=False)
    pd.testing.assert_frame_equal(out, pd.read_csv(submission, dtype=str))
    f.to_csv(dest / "scores.csv", index=False)
    stats = {
        "base": 58823759,
        "rows": len(out),
        "turtles": len(rows),
        "threshold": threshold,
        "candidates": len(f),
        "old_clusters": len(set(old)),
        "new_clusters": len(set(new)),
        "changed_rows": int((out.cluster != base.cluster).sum()),
        "added_pairs": int(
            np.triu((new[:, None] == new) & (old[:, None] != old), 1).sum()
        ),
        "sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
    }
    (dest / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
