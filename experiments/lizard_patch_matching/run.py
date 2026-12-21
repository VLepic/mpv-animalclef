"""Zero-shot lizard belly patch matching and an isolated competition export."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from scipy.cluster.hierarchy import fcluster, linkage

from experiments.hsu_lizard_matching import (
    OUTPUT,
    competition_rows,
    crop_signature,
    square_image,
)
from experiments.lynx_patch_matching.run import (
    SCALES,
    correspondences,
    coverage,
    describe,
    extract_body,
)
from experiments.run_hsu_lizard import article_partition
from tools.check_lizard_spots import spot_agreement, spot_pattern

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
BASE = HERE.parent / "lynx_patch_matching/run/competition/submission_lynx_hardnet.csv"


def assess(xa, xb, a, b, first, second):
    # Use a single canonical similarity transform for the spot test and the montage.
    ia, ib = correspondences(a, b, xa, xb, 0.85)
    src, dst = xa[ia], xb[ib]
    n = coverage(src, dst)
    if n < 4:
        return n, 0.0, 0.0, None
    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        return n, 0.0, 0.0, None
    cosine, overlap = spot_agreement(first, second, matrix)
    return n, cosine, overlap, matrix


def review(frame, ids, gray, transforms):
    explicit = frame[(frame.left == "15286") & (frame.right == "15407")]
    proposals = frame[frame.proposed & ~frame.baseline].sort_values(
        "cos10", ascending=False
    )
    removed = frame[frame.veto].sort_values("cos10")
    near = frame[~frame.baseline & (frame.n10 >= 4)].sort_values(
        ["n10", "cos10"], ascending=False
    )
    selected = pd.concat(
        [explicit, proposals.head(4), removed.head(4), near.head(3)]
    ).drop_duplicates(["left", "right"])
    panels = []
    for row in selected.itertuples():
        i, j = ids.index(row.left), ids.index(row.right)
        mat = transforms.get((row.Index, 10))
        if mat is None:
            continue
        first = cv2.warpAffine(gray[i], mat, (512, 512))
        second = gray[j]
        overlay = np.stack((first, second, first), axis=-1)
        panels.append(
            np.hstack(
                [
                    cv2.cvtColor(first, cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(second, cv2.COLOR_GRAY2BGR),
                    overlay,
                ]
            )
        )
        panel = cv2.resize(panels[-1], (720, 240))
        header = np.zeros((24, 720, 3), np.uint8)
        label = f"{row.left} / {row.right}   6x {row.n6}  10x {row.n10}   spot {row.cos10:.2f}   old={int(row.baseline)}  add={int(row.proposed)}  veto={int(row.veto)}"
        cv2.putText(
            header,
            label,
            (4, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels[-1] = np.vstack((header, panel))
    for k in range(0, len(panels), 3):
        cv2.imwrite(str(RUN / f"review_{k // 3 + 1}.jpg"), np.vstack(panels[k : k + 3]))


def main():
    RUN.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(38)
    torch.set_num_threads(1)
    _, sample, rows = competition_rows()
    ids = rows.image_id.tolist()
    signature = crop_signature(ids)
    base = pd.read_csv(BASE, dtype=str)
    assert (
        hashlib.sha256(BASE.read_bytes()).hexdigest()
        == "da726f516963f5d15c2cb76f211f57d5d32286116811496153a0bc45297170a7"
    )
    assert (
        base.image_id.tolist() == sample.image_id.tolist() and base.image_id.is_unique
    )
    old = base.set_index("image_id").loc[ids, "cluster"].to_numpy()
    frame = pd.read_csv(OUTPUT / "pair_scores.csv", dtype={"left": str, "right": str})
    pairs = np.array(list(combinations(range(len(ids)), 2)))
    l, r = pairs.T
    assert (
        frame.left.tolist() == rows.image_id.iloc[l].tolist()
        and frame.right.tolist() == rows.image_id.iloc[r].tolist()
    )
    frame = frame[
        ["left", "right", "aliked_matches", "sift_matches", "article_edge"]
    ].copy()
    frame["baseline"] = old[l] == old[r]
    original = article_partition(len(ids), pairs, frame.article_edge)
    assert np.array_equal(original[l] == original[r], frame.baseline)
    features, patterns, gray = [], [], []
    for name in ids:
        path = OUTPUT / "crops"
        image = cv2.cvtColor(
            square_image(path / "body" / f"{name}.png"), cv2.COLOR_RGB2GRAY
        )
        mask = square_image(path / "body_mask" / f"{name}.png", mask=True)
        gray.append(image)
        features.append(extract_body(image, mask))
        patterns.append(spot_pattern(image.astype("float32") / 255, mask > 0))
    model = HardNet().cuda().eval()
    transforms = {}
    for index, scale in enumerate(SCALES):
        vec = describe(model, features, rows, index)
        values = []
        for k, (i, j) in enumerate(pairs):
            if i in vec and j in vec:
                n, c, o, m = assess(
                    features[i][0],
                    features[j][0],
                    vec[i],
                    vec[j],
                    patterns[i],
                    patterns[j],
                )
                if m is not None:
                    transforms[k, scale] = m
                values.append((n, c, o))
            else:
                values.append((0, 0.0, 0.0))
        frame[[f"n{scale}", f"cos{scale}", f"overlap{scale}"]] = values
        print(f"Scored {len(pairs)} pairs at {scale}x", flush=True)
    # Two descriptor supports and registered pigment must support additions.
    supported = (
        (frame.n6 >= 4)
        & (frame.n10 >= 6)
        & (frame.overlap6 >= 0.50)
        & (frame.overlap10 >= 0.50)
    )
    frame["proposed"] = supported & (frame.cos6 >= 0.50) & (frame.cos10 >= 0.50)
    # Two strong registrations make conflicting spot evidence interpretable.
    frame["veto"] = (
        frame.article_edge
        & supported
        & (frame.n6 >= 6)
        & (frame.n10 >= 8)
        & (frame.cos6 < 0.42)
        & (frame.cos10 < 0.42)
    )
    retained = article_partition(len(ids), pairs, frame.article_edge & ~frame.veto)
    # Keep retained components intact. Require all cross-pairs to support a merge.
    inside = retained[l] == retained[r]
    strength = np.where(
        inside, 2.0, np.where(frame.proposed, np.minimum(frame.cos6, frame.cos10), 0.0)
    )
    groups = fcluster(
        linkage(2.0 - strength, method="complete"), t=1.5, criterion="distance"
    )
    frame["final"] = groups[l] == groups[r]
    assert np.all(~inside | frame.final) and np.all(
        ~frame.final | inside | frame.proposed
    )
    # Reuse a previous label at most once, reserving it for its largest overlap.
    overlaps = pd.crosstab(groups, old).stack()
    labels = {}
    used = set()
    for (group, label), count in overlaps.sort_values(
        ascending=False, kind="stable"
    ).items():
        if count and group not in labels and label not in used:
            labels[group] = label
            used.add(label)
    new = np.array(
        [labels.get(g, f"cluster_TexasHornedLizards_patch38_{g}") for g in groups]
    )
    assert np.array_equal(new[l] == new[r], frame.final)
    out = base.copy().set_index("image_id")
    out.loc[ids, "cluster"] = new
    out = out.reset_index()
    path = RUN / "submission_lizard_hardnet.csv"
    out.to_csv(path, index=False)
    check = pd.read_csv(path, dtype=str)
    pd.testing.assert_frame_equal(check, out)
    assert (
        check.columns.tolist() == sample.columns.tolist()
        and check.image_id.tolist() == sample.image_id.tolist()
    )
    other = ~base.image_id.isin(ids)
    assert check.loc[other].equals(base.loc[other]) and not check.isna().any().any()
    frame.to_csv(RUN / "pairs.csv", index=False)
    review(frame, ids, gray, transforms)
    stats = {
        "crop_signature": signature,
        "with_descriptors": sum(f is not None for f in features),
        "total_pairs": len(pairs),
        "old_clusters": len(set(old)),
        "new_clusters": len(set(new)),
        "old_pairs": int(frame.baseline.sum()),
        "new_pairs": int(frame.final.sum()),
        "added": int((frame.final & ~frame.baseline).sum()),
        "removed": int((~frame.final & frame.baseline).sum()),
        "proposed_outside": int((~frame.baseline & frame.proposed).sum()),
        "vetoed_edges": int(frame.veto.sum()),
        "changed_rows": int((check.cluster != base.cluster).sum()),
        "rows": len(check),
        "non_lizard_rows": int(other.sum()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (RUN / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
