"""Transfer the frozen patch verifier to two labelled AnimalCLEF holdouts."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, average_precision_score

from experiments.hsu_reproduction.data import OUTPUT, ROOT, SALAMANDER, TURTLE, splits
from experiments.lizard_patch_matching.run import assess
from experiments.lynx_patch_matching.lightglue import fill_counts
from experiments.lynx_patch_matching.run import SCALES, describe, extract_body, merge
from tools.check_lizard_spots import spot_pattern

RUN = Path(__file__).resolve().parent / "run"
SEG = {
    SALAMANDER: ROOT / "outputs/salamander_ablation/processed/c2f9213b56caba0e",
    TURTLE: ROOT
    / "outputs/animal_sam_ablation/SeaTurtleID2022/processed/de51cf46060cada1",
}
RULES = ["lg", "patch6", "patch10", "lg6", "lg10"]


def baseline(kind, rows):
    if kind == SALAMANDER:
        data = pd.read_csv(
            ROOT
            / "experiments/spot_segmentation/runs/hsu_spot_evidence/holdout_partitions.csv",
            dtype={"image_id": str},
        )
        assert data.image_id.tolist() == rows.image_id.tolist()
        return data.split_spot.to_numpy()
    data = np.load(OUTPUT / f"combined_k80_p512/partitions/{kind}_holdout.npz")
    assert data["image_ids"].tolist() == rows.image_id.tolist()
    return data["F"]


def get_inputs(kind, rows, records):
    features, patterns = [], []
    for row in rows.itertuples():
        root = SEG[kind]
        rec = records[row.image_id]
        if rec["status"] != "sam_mask":
            features.append(None)
            patterns.append(None)
            continue
        gray = cv2.imread(str(root / rec["rgb_path"]), cv2.IMREAD_GRAYSCALE)
        x, y, x1, y1 = rec["crop_box"]
        mask = cv2.imread(str(root / rec["mask_path"]), cv2.IMREAD_GRAYSCALE)[
            y:y1, x:x1
        ]
        features.append(extract_body(gray, mask))
        size = tuple(max(1, round(n * 512 / max(gray.shape))) for n in gray.shape[::-1])
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        if kind == SALAMANDER:
            yellow = cv2.imread(str(root / rec["spot_path"]), cv2.IMREAD_GRAYSCALE)
            pattern = cv2.resize(
                yellow.astype("float32") / 255, size, interpolation=cv2.INTER_AREA
            )
            patterns.append((pattern, (mask > 0).astype("uint8")))
        else:
            patterns.append(
                spot_pattern(
                    cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(
                        "float32"
                    )
                    / 255,
                    mask > 0,
                )
            )
    return features, patterns


def shortlist(kind, role, rows, *, use_orientation=True):
    with np.load(
        OUTPUT
        / "embeddings"
        / kind
        / f"{'gallery' if role == 'tune' else role}_miew_ft.npz"
    ) as data:
        idx = pd.Index(data["image_ids"]).get_indexer(rows.image_id)
        assert (idx >= 0).all()
        vec = data["vectors"][idx]
    vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    similarity = vec @ vec.T
    view = rows.orientation.to_numpy()
    supported = (view[:, None] == view) & ~np.isin(view, ["", "unknown"])[None, :]
    if not use_orientation:
        supported[:] = True
    np.fill_diagonal(supported, False)
    top = np.zeros_like(supported)
    for i in rows.index:
        other = np.flatnonzero(supported[i])
        top[i, other[np.argsort(-similarity[i, other], kind="stable")[:12]]] = True
    top |= top.T.copy()
    return top, supported


def score(kind, role, rows, labels, records, model):
    rows = rows.reset_index(drop=True).assign(idx=lambda t: t.index)
    features, patterns = get_inputs(kind, rows, records)
    points = [len(f[0]) if f is not None else 0 for f in features]
    rows.assign(points=points).to_csv(RUN / kind / f"{role}_images.csv", index=False)
    top, supported = shortlist(kind, role, rows)
    view = rows.orientation.to_numpy()
    inside = (labels[:, None] == labels) & supported
    left, right = np.where(np.triu(top | inside, 1))
    frame = pd.DataFrame(
        {
            "i": left,
            "j": right,
            "a": rows.image_id.to_numpy()[left],
            "b": rows.image_id.to_numpy()[right],
            "same": rows.identity.to_numpy()[left] == rows.identity.to_numpy()[right],
            "shortlist": top[left, right],
            "view": view[left],
        }
    )
    for index, scale in enumerate(SCALES):
        vectors = describe(model, features, rows, index)
        measures = []
        for i, j in zip(left, right):
            if i in vectors and j in vectors:
                n, c, o, _ = assess(
                    features[i][0],
                    features[j][0],
                    vectors[i],
                    vectors[j],
                    patterns[i],
                    patterns[j],
                )
            else:
                n, c, o = 0, 0, 0
            measures.append((n, c, o))
        frame[[f"patch{scale}", f"cos{scale}", f"overlap{scale}"]] = measures
    frame["lg"] = np.log1p(
        fill_counts(rows, frame, role, kind=kind, cache_dir=RUN / "hsu_cache").astype(
            float
        )
    )
    for scale in SCALES:
        frame[f"lg{scale}"] = frame.lg + 0.25 * np.log1p(frame[f"patch{scale}"])
    frame.to_csv(RUN / kind / f"{role}_pairs.csv", index=False)
    print(kind, role, "scored", len(frame), flush=True)
    return frame


def evaluate(kind, views, model):
    dest = RUN / kind
    dest.mkdir(exist_ok=True, parents=True)
    hold = views["holdout"].copy()
    gallery = views["gallery"]
    tune = gallery[~gallery.identity.isin(hold.identity)].copy()
    if len(tune) > 384:
        # Sample whole small batches of gallery identities to retain genuine positive pairs.
        selected = []
        rng = np.random.default_rng(39)
        for identity in rng.permutation(tune.identity.unique()):
            indices = tune.index[tune.identity == identity]
            selected.extend(
                rng.choice(
                    indices, min(8, len(indices), 384 - len(selected)), replace=False
                )
            )
            if len(selected) == 384:
                break
        tune = tune.loc[sorted(selected)]
    assert set(tune.identity).isdisjoint(hold.identity)
    base = baseline(kind, hold)
    regs = {
        r["image_id"]: r for r in json.loads((SEG[kind] / "records.json").read_text())
    }
    t = score(kind, "tune", tune, np.arange(len(tune)), regs, model)
    h = score(kind, "holdout", hold, base, regs, model)
    truth = hold.identity.to_numpy()
    pred = hold[["image_id", "identity", "orientation"]].assign(baseline=base)
    summary = {}

    def record(name, labels):
        same = labels[:, None] == labels
        was = base[:, None] == base
        correct = truth[:, None] == truth
        add = np.triu(same & ~was, 1)
        drop = np.triu(was & ~same, 1)
        pred[name] = labels
        summary[name] = {
            "ari": adjusted_rand_score(truth, labels),
            "clusters": len(set(labels)),
            "added_tp": int((add & correct).sum()),
            "added_fp": int((add & ~correct).sum()),
            "removed_tp": int((drop & correct).sum()),
            "removed_fp": int((drop & ~correct).sum()),
        }

    record("baseline", base)
    short = h[h.shortlist]
    for name in RULES:
        threshold = np.nextafter(t.loc[~t.same, name].max(), np.inf)
        record(name, merge(base, short, name, threshold))
        summary[name].update(
            threshold=float(threshold),
            tuning_ap=average_precision_score(t.same, t[name]),
            holdout_ap=average_precision_score(short.same, short[name]),
        )
    # Separate experiment following the lizard rule. Use all within-cluster same-view
    # pairs for possible vetoes. Preserve all unscored within-cluster links.
    supported = (
        (h.patch6 >= 4) & (h.patch10 >= 6) & (h.overlap6 >= 0.5) & (h.overlap10 >= 0.5)
    )
    veto = (
        supported
        & (h.patch6 >= 6)
        & (h.patch10 >= 8)
        & (h.cos6 < 0.42)
        & (h.cos10 < 0.42)
    )
    keep = base[:, None] == base
    a, b = h.loc[veto, ["i", "j"]].to_numpy().T
    keep[a, b] = False
    keep[b, a] = False
    _, parts = connected_components(keep, directed=False)
    record("pattern_veto", parts)
    confirm = h.loc[h.shortlist & supported & (h.cos6 >= 0.5) & (h.cos10 >= 0.5)].copy()
    confirm["strength"] = np.minimum(confirm.cos6, confirm.cos10)
    # Complete linkage of retained components, in order of support. Require every cross-pair.
    labels = parts.copy()
    edges = np.zeros(keep.shape, dtype=bool)
    a, b = confirm[["i", "j"]].to_numpy().T
    edges[a, b] = True
    edges[b, a] = True
    for row in confirm.sort_values(
        "strength", ascending=False, kind="stable"
    ).itertuples():
        a, b = labels[row.i], labels[row.j]
        if a != b and edges[np.ix_(labels == a, labels == b)].all():
            labels[labels == b] = a
    record("pattern_both", labels)
    pred.to_csv(dest / "partitions.csv", index=False)
    (dest / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(kind, json.dumps(summary), flush=True)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(1)
    views = splits()[2]
    model = HardNet().cuda().eval()
    for kind in (SALAMANDER, TURTLE):
        evaluate(kind, views[kind], model)


if __name__ == "__main__":
    main()
