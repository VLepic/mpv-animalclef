"""Export experiment 37 with frozen parameters on top of submission 58559320."""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments.hsu_reproduction.data import LYNX, OUTPUT, ROOT, splits
from experiments.lynx_patch_matching.lightglue import fill_counts
from experiments.lynx_patch_matching.run import (
    DEST,
    SCALES,
    SEED,
    SEG,
    candidates,
    describe,
    extract,
    merge,
    pair_scores,
)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    torch.set_num_threads(1)
    target = DEST / "competition"
    target.mkdir(exist_ok=True)
    _, sample, views = splits()
    rows = views[LYNX]["test"].assign(idx=lambda t: t.index)
    previous = ROOT / "experiments/spot_segmentation/runs/hsu_spot_evidence/competition"
    previous_csv = previous / "submission_hsu_spot_veto.csv"
    baseline_hash = hashlib.sha256(previous_csv.read_bytes()).hexdigest()
    assert (
        baseline_hash
        == json.loads((previous / "kaggle_result.json").read_text())[
            "submission_sha256"
        ]
    )
    baseline = pd.read_csv(previous_csv, dtype=str)
    assert (
        baseline.columns.tolist() == sample.columns.tolist()
        and baseline.image_id.tolist() == sample.image_id.tolist()
    )
    assert baseline.image_id.is_unique and not baseline.isna().any().any()
    partitions = np.load(OUTPUT / "combined_k80_p512/partitions/LynxID2025_test.npz")
    assert partitions["image_ids"].tolist() == rows.image_id.tolist()
    labels = baseline.set_index("image_id").loc[rows.image_id, "cluster"].to_numpy()
    assert labels.tolist() == [f"cluster_{LYNX}_hsu_{n}" for n in partitions["F"]]
    records = {r["image_id"]: r for r in json.loads((SEG / "records.json").read_text())}
    features = [extract(row, records) for row in rows.itertuples()]
    model = HardNet().cuda().eval()
    weights = torch.hub.get_dir() + "/checkpoints/checkpoint_liberty_with_aug.pth"
    with open(weights, "rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == json.loads((DEST / "metrics.json").read_text())["pretrained_sha256"]
        )
    vectors = describe(model, features, rows, SCALES.index(10))
    pairs = candidates(rows, "test")
    frame = pd.DataFrame(pairs, columns=["i", "j", "miew"])
    frame["hardnet_10"] = pair_scores(features, vectors, pairs)
    frame["lg"] = fill_counts(rows, frame, "test")
    assert (frame.lg >= 0).all()
    frame["score"] = np.log1p(frame.lg.astype(float)) + 0.25 * np.log1p(
        frame.hardnet_10
    )
    threshold = json.loads((DEST / "lightglue_metrics.json").read_text())[
        "lightglue_plus_hardnet_10"
    ]["threshold"]
    new = merge(labels, frame, "score", threshold)
    output = baseline.copy().set_index("image_id")
    output.loc[rows.image_id, "cluster"] = new
    output = output.reset_index()
    changed = baseline.cluster != output.cluster
    assert not changed[~baseline.image_id.isin(rows.image_id)].any()
    assert changed.any() and not output.isna().any().any()
    path = target / "submission_lynx_hardnet.csv"
    output.to_csv(path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype=str), output)
    stats = {
        "base": 58559320,
        "baseline_hash": baseline_hash,
        "threshold": threshold,
        "rows": len(output),
        "lynx_images": len(rows),
        "images_with_descriptors": len(vectors),
        "candidate_pairs": len(frame),
        "changed_rows": int(changed.sum()),
        "old_clusters": len(set(labels)),
        "new_clusters": len(set(new)),
        "added_pairs": int(
            np.triu((new[:, None] == new) & (labels[:, None] != labels), 1).sum()
        ),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    frame.assign(
        image_id_a=rows.image_id.to_numpy()[frame.i],
        image_id_b=rows.image_id.to_numpy()[frame.j],
    ).to_csv(target / "pair_scores.csv", index=False)
    (target / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
