"""Link opposite flanks through a labelled same-flank gallery, using a locked calibration."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import LYNX, OUTPUT, ROOT, splits
from experiments.hsu_reproduction.features import MIEW_SIZE, Miew, embed

OUT = Path(__file__).resolve().parent / "lynx"
BASE = (
    ROOT
    / "experiments/salamander_turtle_patches/run/competition_turtle/submission_turtle_hardnet6.csv"
)


def vectors(role, rows):
    base = OUT if role == "tune" else OUTPUT
    with np.load(base / "embeddings" / LYNX / f"{role}_miew_ft.npz") as f:
        ix = pd.Index(f["image_ids"]).get_indexer(rows.image_id)
        assert (ix >= 0).all()
        return f["vectors"][ix]


def matches(rows, vec, gallery, gv):
    records = []
    for side in ("left", "right"):
        q = np.flatnonzero(rows.orientation == side)
        g = np.flatnonzero(gallery.orientation == side)
        ids = gallery.identity.to_numpy()[g]
        identity = np.unique(ids)
        sim = vec[q] @ gv[g].T
        scores = np.stack([sim[:, ids == k].max(1) for k in identity], axis=1)
        rank = np.argsort(-scores, kind="stable")[:, :2]
        for pos, idx in enumerate(q):
            a, b = rank[pos]
            records.append(
                (
                    idx,
                    rows.image_id[idx],
                    side,
                    identity[a],
                    scores[pos, a],
                    scores[pos, a] - scores[pos, b],
                )
            )
    return pd.DataFrame(
        records, columns=["idx", "image_id", "side", "anchor", "score", "margin"]
    )


def bridge(rows, labels, m, minimum, margin):
    m = m.copy()
    m["base"] = labels[m.idx]
    m["accepted"] = (m.score >= minimum) & (m.margin >= margin)
    accepted = m[m.accepted]
    signatures = {}
    for label, g in accepted.groupby("base"):
        if g.anchor.nunique() == 1:
            signatures[label] = (
                g.anchor.iloc[0],
                g.groupby("side").score.max().to_dict(),
            )
    edges = []
    for a, b in combinations(sorted(signatures), 2):
        x, s = signatures[a]
        y, t = signatures[b]
        if x != y:
            continue
        strength = [
            min(s[u], t[v])
            for u, v in (("left", "right"), ("right", "left"))
            if u in s and v in t
        ]
        if strength:
            edges.append((max(strength), a, b, x))
    used = set()
    out = labels.copy()
    kept = []
    for strength, a, b, x in sorted(edges, key=lambda e: -e[0]):
        if a in used or b in used:
            continue
        used.update((a, b))
        out[labels == b] = a
        kept.append((a, b, x, strength))
    return out, m, pd.DataFrame(kept, columns=["group_a", "group_b", "anchor", "score"])


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    meta, _, views = splits()
    g, h = views[LYNX]["gallery"], views[LYNX]["holdout"]
    t = meta[
        meta.dataset.eq(LYNX)
        & meta.role.eq("tuning")
        & ~meta.identity.isin(h.identity)
        & meta.orientation.isin(["left", "right"])
    ].reset_index(drop=True)
    assert set(t.image_id).isdisjoint(g.image_id) and set(t.identity).isdisjoint(
        h.identity
    )
    if not (OUT / "embeddings" / LYNX / "tune_miew_ft.npz").exists():
        model = Miew().cuda().eval()
        model.load_state_dict(
            torch.load(OUTPUT / "weights" / f"{LYNX}.pt", weights_only=True),
            strict=False,
        )
        embed("miew_ft", model, t, LYNX, "tune", MIEW_SIZE, destination=OUT)
    gv = vectors("gallery", g)
    tune = matches(t, vectors("tune", t), g, gv)
    correct = t.identity.to_numpy()[tune.idx] == tune.anchor.to_numpy()
    trials = []
    for margin in (0, 0.025, 0.05, 0.10, 0.15, 0.20):
        eligible = tune.margin >= margin
        cutoff = (
            float(
                np.nextafter(
                    float(tune.loc[eligible & ~correct, "score"].max()), np.inf
                )
            )
            if (eligible & ~correct).any()
            else -1.0
        )
        passed = eligible & (tune.score.astype(float) >= cutoff)
        trials.append(
            (
                int((passed & correct).sum()),
                margin,
                cutoff,
                int((passed & ~correct).sum()),
            )
        )
    n, margin, cutoff, fp = max(trials, key=lambda v: (v[0], v[1]))
    assert fp == 0
    pd.DataFrame(trials, columns=["correct", "margin", "cutoff", "wrong"]).to_csv(
        OUT / "calibration.csv", index=False
    )
    summary = {
        "cal_images": len(t),
        "cal_ids": t.identity.nunique(),
        "cal_known": int(t.identity.isin(g.identity).sum()),
        "cal_correct": n,
        "margin": margin,
        "cutoff": cutoff,
    }
    for role in ("holdout", "test"):
        rows = views[LYNX][role]
        if role == "holdout":
            src = pd.read_csv(
                ROOT / "experiments/lynx_patch_matching/run/partitions.csv",
                dtype={"image_id": str},
            )
            labels = (
                src.set_index("image_id")
                .loc[rows.image_id, "lightglue_plus_hardnet_10"]
                .to_numpy()
            )
        else:
            labels = (
                pd.read_csv(BASE, dtype=str)
                .set_index("image_id")
                .loc[rows.image_id, "cluster"]
                .to_numpy()
            )
        matches_df = matches(rows, vectors(role, rows), g, gv)
        matches_df["score"] = matches_df.score.astype(float)
        new, match, edges = bridge(rows, labels, matches_df, cutoff, margin)
        a, b = np.where(np.triu((labels[:, None] != labels) & (new[:, None] == new), 1))
        stats = {
            "bridges": len(edges),
            "pairs": len(a),
            "accepted_photos": int(match.accepted.sum()),
            "groups": len(set(new)),
        }
        if role == "holdout":
            ids = rows.identity.to_numpy()
            view = rows.orientation.to_numpy()
            flank = ((view[a] == "left") & (view[b] == "right")) | (
                (view[a] == "right") & (view[b] == "left")
            )
            known = rows.identity.isin(g.identity).to_numpy()
            accepted = match[match.accepted]
            stats.update(
                ari=adjusted_rand_score(ids, new),
                base_ari=adjusted_rand_score(ids, labels),
                tp=int((ids[a] == ids[b]).sum()),
                fp=int((ids[a] != ids[b]).sum()),
                lr_tp=int(((ids[a] == ids[b]) & flank).sum()),
                lr_fp=int(((ids[a] != ids[b]) & flank).sum()),
                unknown_view_pairs=int(
                    ((view[a] == "unknown") | (view[b] == "unknown")).sum()
                ),
                false_anchors=int((ids[accepted.idx] != accepted.anchor).sum()),
                novel_accepted=int((~known[accepted.idx]).sum()),
                novel_flank=int(
                    (~known & rows.orientation.isin(["left", "right"]).to_numpy()).sum()
                ),
            )
        summary[role] = stats
        match.to_csv(OUT / f"{role}_anchors.csv", index=False)
        edges.to_csv(OUT / f"{role}_bridges.csv", index=False)
        pd.DataFrame({"image_id": rows.image_id, "base": labels, "new": new}).to_csv(
            OUT / f"{role}_groups.csv", index=False
        )
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
