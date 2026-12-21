"""Export turtle-only HardNet 6x from experiment 39 on submission 58823156."""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import OUTPUT, ROOT, TURTLE, splits
from experiments.lynx_patch_matching.run import SCALES, describe, merge, pair_scores
from experiments.salamander_turtle_patches.run import RUN, SEG, get_inputs, shortlist


def patch_scores(rows, role, records, model):
    features, _ = get_inputs(TURTLE, rows, records)
    descriptors = describe(model, features, rows, SCALES.index(6))
    top, _ = shortlist(TURTLE, role, rows, use_orientation=False)
    i, j = np.where(np.triu(top, 1))
    scores = pair_scores(features, descriptors, zip(i, j, [None] * len(i)))
    frame = pd.DataFrame(
        {
            "i": i,
            "j": j,
            "image_a": rows.image_id.to_numpy()[i],
            "image_b": rows.image_id.to_numpy()[j],
            "patch6": scores,
        }
    )
    return frame, len(descriptors)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(1)
    dest = RUN / "competition_turtle"
    dest.mkdir(exist_ok=True)
    base_dir = ROOT / "experiments/lynx_patch_matching/run/competition"
    source = base_dir / "submission_lynx_hardnet.csv"
    receipt = json.loads((base_dir / "kaggle_result.json").read_text())
    assert (
        receipt["submission_id"] == 58823156
        and hashlib.sha256(source.read_bytes()).hexdigest()
        == receipt["submission_sha256"]
    )
    base = pd.read_csv(source, dtype=str)
    _, sample, views = splits()
    rows = views[TURTLE]["test"].reset_index(drop=True)
    assert (
        base.image_id.tolist() == sample.image_id.tolist()
        and base.columns.tolist() == sample.columns.tolist()
    )
    assert base.image_id.is_unique and rows.image_id.is_unique
    labels = base.set_index("image_id").loc[rows.image_id, "cluster"].to_numpy()
    with np.load(OUTPUT / f"combined_k80_p512/partitions/{TURTLE}_test.npz") as archive:
        assert archive["image_ids"].tolist() == rows.image_id.tolist()
        assert labels.tolist() == [f"cluster_{TURTLE}_hsu_{n}" for n in archive["F"]]
    records = {
        r["image_id"]: r for r in json.loads((SEG[TURTLE] / "records.json").read_text())
    }
    model = HardNet().cuda().eval()
    audit = {}
    for role in ("tune", "holdout"):
        labelled = pd.read_csv(
            RUN / TURTLE / f"{role}_images.csv",
            dtype={"image_id": str},
            keep_default_na=False,
        )
        check, _ = patch_scores(labelled, role, records, model)
        identity = labelled.identity.to_numpy()
        check["same"] = identity[check.i] == identity[check.j]
        check.to_csv(dest / f"{role}_pairs.csv", index=False)
        if role == "tune":
            tune_threshold = float(
                np.nextafter(float(check.loc[~check.same, "patch6"].max()), np.inf)
            )
        else:
            old = pd.read_csv(RUN / TURTLE / "partitions.csv", dtype={"image_id": str})
            assert old.image_id.tolist() == labelled.image_id.tolist()
            original = old.baseline.to_numpy()
            pred = merge(original, check, "patch6", tune_threshold)
            added = np.triu(
                (pred[:, None] == pred) & (original[:, None] != original), 1
            )
            correct = identity[:, None] == identity
            audit = {
                "holdout_ari": adjusted_rand_score(identity, pred),
                "holdout_added_tp": int((added & correct).sum()),
                "holdout_added_fp": int((added & ~correct).sum()),
            }
        print(role, len(check), "pairs", tune_threshold, audit, flush=True)
    frame, n_descriptors = patch_scores(rows, "test", records, model)
    threshold = tune_threshold
    new = merge(labels, frame, "patch6", threshold)
    out = base.copy().set_index("image_id")
    out.loc[rows.image_id, "cluster"] = new
    out = out.reset_index()
    other = ~out.image_id.isin(rows.image_id)
    assert base.loc[other].equals(out.loc[other]) and not out.isna().any().any()
    path = dest / "submission_turtle_hardnet6.csv"
    out.to_csv(path, index=False)
    pd.testing.assert_frame_equal(out, pd.read_csv(path, dtype=str))
    frame.to_csv(dest / "pairs.csv", index=False)
    stats = {
        "base": 58823156,
        **audit,
        "shortlist": "12 nearest MiewID neighbours across all views",
        "rows": len(out),
        "turtles": len(rows),
        "with_descriptors": n_descriptors,
        "candidate_pairs": len(frame),
        "threshold": threshold,
        "old_clusters": len(set(labels)),
        "new_clusters": len(set(new)),
        "changed_rows": int((out.cluster != base.cluster).sum()),
        "added_pairs": int(
            np.triu((new[:, None] == new) & (labels[:, None] != labels), 1).sum()
        ),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (dest / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
