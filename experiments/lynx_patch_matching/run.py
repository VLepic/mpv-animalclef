"""Same-flank lynx patch descriptor experiment. Run as a module from /workspace."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from sklearn.metrics import adjusted_rand_score, average_precision_score
from torch.nn import functional as F

from experiments.hsu_reproduction.data import LYNX, OUTPUT, ROOT, splits

DEST = Path(__file__).resolve().parent / "run"
SEG = ROOT / "outputs/animal_sam_ablation" / LYNX / "processed/048dc86fc28e3743"
WIDTH = 192
SCALES = (6, 10)
SEED = 37


def load_rows():
    _, _, partitions = splits()
    hold = partitions[LYNX]["holdout"]
    gallery = partitions[LYNX]["gallery"]
    eligible = gallery[
        ~gallery.identity.isin(hold.identity)
        & gallery.orientation.isin(["left", "right"])
    ]
    # Alternating large and small groups gives each development split multiple identities.
    ids = eligible.identity.value_counts().index
    tune = eligible[eligible.identity.isin(ids[1::2])]
    train = eligible[eligible.identity.isin(ids[::2])]
    frames = [
        train.assign(role="train"),
        tune.assign(role="tune"),
        hold.assign(role="holdout"),
    ]
    rows = pd.concat(frames, ignore_index=True)
    assert (
        rows.groupby("identity").role.nunique().max() == 1 and rows.image_id.is_unique
    )
    return rows


def extract(row, records):
    record = records[row.image_id]
    if row.orientation not in ("left", "right") or record["status"] != "sam_mask":
        return None
    gray = cv2.imread(str(SEG / record["rgb_path"]), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(SEG / record["mask_path"]), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = record["crop_box"]
    mask = mask[y0:y1, x0:x1]
    return extract_body(gray, mask)


def extract_body(gray, mask):
    assert mask.shape == gray.shape
    size = tuple(max(1, round(dim * 512 / max(gray.shape))) for dim in gray.shape[::-1])
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    # Include the image boundary when measuring how much foreground surrounds a point.
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    sift = cv2.SIFT_create(contrastThreshold=0.015)
    points, desc = sift.detectAndCompute(gray, mask)
    selected, seen = [], set()
    for i in sorted(range(len(points)), key=lambda i: -points[i].response):
        p = points[i]
        x, y = np.rint(p.pt).astype(int)
        if dist[y, x] < 4 * p.size or (x, y) in seen:
            continue
        selected.append(i)
        seen.add((x, y))
        if len(selected) == WIDTH:
            break
    if len(selected) < 2:
        return None
    patches = []
    xy = np.float32([points[i].pt for i in selected])
    for support in SCALES:
        batch = []
        for i in selected:
            p = points[i]
            angle = np.deg2rad(p.angle)
            a, b = p.size * support / 32 * np.array([np.cos(angle), np.sin(angle)])
            matrix = np.float32(
                [[a, -b, p.pt[0] - 15.5 * (a - b)], [b, a, p.pt[1] - 15.5 * (a + b)]]
            )
            batch.append(
                cv2.warpAffine(
                    gray,
                    matrix,
                    (32, 32),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                )
            )
        patches.append(np.stack(batch))
    root = np.sqrt(
        desc[selected] / np.maximum(desc[selected].sum(axis=1, keepdims=True), 1e-8)
    )
    return xy, root, patches


def candidates(rows, gallery_or_holdout, *, feature_root=OUTPUT):
    data = np.load(feature_root / "embeddings" / LYNX / f"{gallery_or_holdout}_miew_ft.npz")
    index = pd.Index(data["image_ids"]).get_indexer(rows.image_id)
    assert (index >= 0).all()
    vec = data["vectors"][index]
    vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    sim = vec @ vec.T
    pairs = set()
    for side in ("left", "right"):
        group = np.flatnonzero(rows.orientation.to_numpy() == side)
        for i in group:
            others = group[group != i]
            for j in others[np.argsort(-sim[i, others], kind="stable")[:12]]:
                pairs.add(tuple(sorted((i, j))))
    return [(rows.index[i], rows.index[j], float(sim[i, j])) for i, j in sorted(pairs)]


def correspondences(a, b, xa, xb, ratio):
    # Unit descriptors. The ratio is defined on Euclidean distances.
    sim = a @ b.T
    match = sim.argmax(1)
    second = np.partition(sim, -2, axis=1)[:, -2]
    keep = (sim.argmax(0)[match] == np.arange(len(a))) & (
        1 - sim[np.arange(len(a)), match] < ratio**2 * (1 - second)
    )
    i = np.flatnonzero(keep)
    if len(i) < 3:
        return i[:0], i[:0]
    j = match[i]
    matrix, mask = cv2.estimateAffinePartial2D(
        xa[i],
        xb[j],
        method=cv2.RANSAC,
        ransacReprojThreshold=5,
        maxIters=350,
        refineIters=5,
    )
    if matrix is None or not 0.4 < np.linalg.norm(matrix[:, 0]) < 2.5:
        return i[:0], j[:0]
    valid = mask.ravel().astype(bool)
    return i[valid], j[valid]


def coverage(x, y):
    if not len(x):
        return 0
    cells = min(len(np.unique((z // 32).astype(int), axis=0)) for z in (x, y))
    return min(len(x), cells * 2) if cells >= 3 else 0


def real_matches(rows, features, pairs):
    real = []
    for i, j, _ in pairs:
        if (
            rows.at[i, "identity"] != rows.at[j, "identity"]
            or features[i] is None
            or features[j] is None
        ):
            continue
        xa, a, _ = features[i]
        xb, b, _ = features[j]
        ia, ib = correspondences(a, b, xa, xb, 0.76)
        if coverage(xa[ia], xb[ib]) >= 6:
            real.extend((i, int(u), j, int(v)) for u, v in zip(ia, ib))
    return np.array(real, dtype=int).reshape(-1, 4)


def augment(x):
    n = len(x)
    theta = torch.eye(2, 3, device=x.device)[None].repeat(n, 1, 1)
    theta += torch.randn_like(theta) * 0.08
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    warped = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    gamma = torch.rand((n, 1, 1, 1), device=x.device) * 0.8 + 0.65
    return warped.clamp(0, 1).pow(gamma) + torch.randn_like(x) * 0.035


def finetune(features, rows, real):
    rng = np.random.default_rng(SEED)
    train = [i for i in rows.index[rows.role == "train"] if features[i] is not None]
    positions = {
        i: offset
        for i, offset in zip(
            train, np.cumsum([0] + [len(features[i][0]) for i in train])
        )
    }
    bank = torch.from_numpy(
        np.concatenate([np.stack(features[i][2], axis=1) for i in train])
    ).cuda()
    model = HardNet().cuda().eval()
    for layer in model.features[:12].parameters():
        layer.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001
    )
    # Freeze pretrained batch statistics and dropout for this small adaptation.
    history = []
    for step in range(250):
        a = rng.integers(len(bank), size=96)
        b = a.copy()
        if len(real):
            for k, (i, u, j, v) in enumerate(
                real[rng.choice(len(real), 48, replace=False)]
            ):
                a[k], b[k] = positions[i] + u, positions[j] + v
        support = rng.integers(2, size=len(a))
        x, y = [augment(bank[ix, support, None].float() / 255) for ix in (a, b)]
        da, db = model(torch.cat((x, y))).chunk(2)
        d = (2 - 2 * (da @ db.T)).clamp_min(1e-6).sqrt()
        # Duplicated physical endpoints must never become batch-hard negatives.
        conflict = (
            (a[:, None] == a)
            | (b[:, None] == b)
            | (a[:, None] == b)
            | (b[:, None] == a)
        )
        neg = d.masked_fill(torch.as_tensor(conflict, device=d.device), 4)
        loss = (
            (0.6 + d.diag() - torch.minimum(neg.min(1).values, neg.min(0).values))
            .clamp_min(0)
            .mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    pd.DataFrame({"loss": history}).to_csv(DEST / "training.csv", index=False)
    torch.save(model.state_dict(), DEST / "hardnet_lynx.pt")
    return model


@torch.inference_mode()
def describe(model, features, rows, support):
    out = {}
    for i in rows.index:
        if features[i] is None:
            continue
        patches = features[i][2][support]
        x = torch.from_numpy(patches[:, None]).cuda().float() / 255
        out[i] = model(x).cpu().numpy()
    return out


def pair_scores(features, vectors, pairs):
    scores = []
    for i, j, _ in pairs:
        if i not in vectors or j not in vectors:
            scores.append(0)
            continue
        xa, xb = features[i][0], features[j][0]
        a, b = correspondences(vectors[i], vectors[j], xa, xb, 0.85)
        scores.append(coverage(xa[a], xb[b]))
    return np.array(scores)


def pair_metrics(frame, column, budget):
    order = frame.groupby(column).same.agg(["sum", "count"]).sort_index(ascending=False)
    tp = order["sum"].cumsum()
    fp = (order["count"] - order["sum"]).cumsum()
    valid = fp <= budget
    return {
        "AP": average_precision_score(frame.same, frame[column]),
        "TP_at_budget": int(tp[valid].iloc[-1]) if valid.any() else 0,
        "FP_at_budget": int(fp[valid].iloc[-1]) if valid.any() else 0,
    }


def merge(labels, frame, score, threshold):
    # One pass of disjoint cluster merges, ranked by strongest supporting photo pair.
    out = labels.copy()
    used = set()
    for row in (
        frame[frame[score] >= threshold]
        .sort_values(score, ascending=False, kind="stable")
        .itertuples()
    ):
        a, b = labels[row.i], labels[row.j]
        if a != b and a not in used and b not in used:
            out[labels == b] = a
            used.update((a, b))
    return out


def main():
    DEST.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows = load_rows()
    records = {r["image_id"]: r for r in json.loads((SEG / "records.json").read_text())}
    features = [extract(row, records) for row in rows.itertuples()]
    rows["points"] = [0 if item is None else len(item[0]) for item in features]
    rows.to_csv(DEST / "images.csv", index=True, index_label="idx")
    train, tune, hold = [
        rows[rows.role == role] for role in ("train", "tune", "holdout")
    ]
    real = real_matches(rows, features, candidates(train, "gallery"))
    pd.DataFrame(real, columns=["i", "point_i", "j", "point_j"]).to_csv(
        DEST / "pseudo_pairs.csv", index=False
    )
    if len(real):
        rng = np.random.default_rng(SEED)
        sample = real[rng.choice(len(real), min(len(real), 48), replace=False)]
        tiles = [
            np.hstack(
                [
                    features[i][2][1][u],
                    features[j][2][1][v],
                    np.full((32, 4), 128, np.uint8),
                ]
            )
            for i, u, j, v in sample
        ]
        if len(tiles) == 48:
            cv2.imwrite(
                str(DEST / "pseudo_examples.png"),
                np.vstack([np.hstack(tiles[k : k + 6]) for k in range(0, 48, 6)]),
            )
    print(
        "point counts",
        rows.groupby("role").points.agg(["size", "sum"]),
        "pseudo matches",
        len(real),
        flush=True,
    )
    model = finetune(features, rows, real)
    pairs = candidates(tune, "gallery") + candidates(hold, "holdout")
    frame = pd.DataFrame(pairs, columns=["i", "j", "miew"])
    frame["role"] = rows.role.to_numpy()[frame.i]
    frame["same"] = (
        rows.identity.to_numpy()[frame.i] == rows.identity.to_numpy()[frame.j]
    )
    evaluation = rows[rows.role != "train"]
    root = {i: features[i][1] for i in evaluation.index if features[i] is not None}
    frame["rootsift"] = pair_scores(features, root, pairs)
    methods = ["rootsift"]
    for name, net in [("hardnet", HardNet().cuda().eval()), ("lynx", model)]:
        for support, scale in enumerate(SCALES):
            key = f"{name}_{scale}"
            frame[key] = pair_scores(
                features, describe(net, features, evaluation, support), pairs
            )
            methods.append(key)
            print("scored", key, flush=True)
    base = np.load(OUTPUT / "combined_k80_p512/partitions/LynxID2025_holdout.npz")
    assert base["image_ids"].tolist() == hold.image_id.tolist()
    labels = base["F"]
    truth = hold.identity.to_numpy()
    start = hold.index[0]
    pred = pd.DataFrame(
        {"image_id": hold.image_id, "identity": truth, "baseline": labels}
    )
    report = {"baseline_ari": adjusted_rand_score(truth, labels), "methods": {}}
    for key in ["miew"] + methods:
        tune_pairs = frame[frame.role == "tune"]
        # Tune fixed threshold for zero false matches. No holdout-derived decision.
        threshold = float(
            np.nextafter(float(tune_pairs.loc[~tune_pairs.same, key].max()), np.inf)
        )
        h = frame[frame.role == "holdout"].copy()
        h[["i", "j"]] -= start
        proposed = merge(labels, h, key, threshold)
        pred[key] = proposed
        changes = np.triu(
            (proposed[:, None] == proposed) & (labels[:, None] != labels), k=1
        )
        correct = truth[:, None] == truth
        accepted = h[key] >= threshold
        m = pair_metrics(h, key, int((~h.same).sum() * 0.01))
        m.update(
            threshold=threshold,
            accepted_tp=int((accepted & h.same).sum()),
            accepted_fp=int((accepted & ~h.same).sum()),
            added_tp=int((changes & correct).sum()),
            added_fp=int((changes & ~correct).sum()),
            clusters=len(set(proposed)),
            ari=adjusted_rand_score(truth, proposed),
            tune_ap=average_precision_score(tune_pairs.same, tune_pairs[key]),
        )
        report["methods"][key] = m
    frame.to_csv(DEST / "scores.csv", index=False)
    pred.to_csv(DEST / "partitions.csv", index=False)
    report["pretrained_sha256"] = hashlib.sha256(
        (
            Path(torch.hub.get_dir()) / "checkpoints/checkpoint_liberty_with_aug.pth"
        ).read_bytes()
    ).hexdigest()
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
