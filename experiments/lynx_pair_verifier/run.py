"""Train an all-view verifier and apply its frozen operating point to archived lynx clusters."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import LYNX, OUTPUT, ROOT, splits
from experiments.lynx_candidate_audit.run import rank
from experiments.lynx_pair_verifier.features import NAMES, OUT, tuning_rows

FEATURES = [
    f"{name}_{feature}"
    for name in NAMES
    for feature in ("cos", "margin", "mutual_rank", "overlap")
] + ["same_flank", "opposite_flank", "unknown", "same_view"]


def descriptors(rows, name):
    chunks = []
    for role, group in rows.groupby("role"):
        root = OUT if role == "tuning" else OUTPUT
        with np.load(root / "embeddings" / LYNX / f"{role}_{name}.npz") as f:
            idx = pd.Index(f["image_ids"]).get_indexer(group.image_id)
            assert min(idx) >= 0
            chunks.append(pd.DataFrame(f["vectors"][idx], index=group.index))
    x = pd.concat(chunks).loc[rows.index].to_numpy()
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def candidates(rows):
    view = rows.orientation.to_numpy()
    for name in NAMES:
        x = descriptors(rows, name)
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        ranks = rank(sim, np.isfinite(sim))
        neighbors = ranks <= 12
        if name == "miew_ft":
            i, j = np.where(np.triu(neighbors | neighbors.T, 1))
            pairs = pd.DataFrame({"i": i, "j": j})
        near = neighbors.astype(np.int32)
        floor = np.partition(sim, -12, axis=1)[:, -12]
        pairs[name + "_cos"] = sim[i, j]
        pairs[name + "_margin"] = sim[i, j] - np.maximum(floor[i], floor[j])
        pairs[name + "_mutual_rank"] = np.log1p(np.maximum(ranks[i, j], ranks[j, i]))
        pairs[name + "_overlap"] = (near @ near.T)[i, j]
    both_flanks = np.isin(view[i], ["left", "right"]) & np.isin(
        view[j], ["left", "right"]
    )
    pairs["same_view"] = view[i] == view[j]
    pairs["same_flank"] = both_flanks & pairs.same_view
    pairs["opposite_flank"] = both_flanks & ~pairs.same_view
    pairs["unknown"] = (view[i] == "unknown") | (view[j] == "unknown")
    return pairs


def truth(rows, pairs):
    labels = rows.identity.to_numpy()
    return labels[pairs.i] == labels[pairs.j]


def cutoff(scores, correct):
    # Keep ties intact; require at least 20 calibration edges and 99% pair precision.
    curve = (
        pd.DataFrame({"score": scores, "tp": correct.astype(int)})
        .groupby("score")
        .tp.agg(["sum", "size"])
        .sort_index(ascending=False)
        .cumsum()
    )
    eligible = curve[(curve["size"] >= 20) & (curve["sum"] >= 0.99 * curve["size"])]
    return (
        float(eligible.index[-1])
        if len(eligible)
        else float(np.nextafter(max(scores), np.inf))
    )


def merge(base, pairs, score, threshold):
    # Same single-pass rule as the archived branch; each initial cluster can merge once.
    labels = base.copy()
    used = set()
    accepted = []
    for pos in np.argsort(-score, kind="stable"):
        if score[pos] < threshold:
            break
        i, j = pairs.iloc[pos][["i", "j"]].astype(int)
        a, b = base[i], base[j]
        if a == b or a in used or b in used:
            continue
        labels[base == b] = a
        used.update((a, b))
        accepted.append(pos)
    return labels, accepted


def pair_counts(score, threshold, correct):
    take = score >= threshold
    return {
        "accepted_tp": int((take & correct).sum()),
        "accepted_fp": int((take & ~correct).sum()),
    }


def main():
    meta, _, views = splits()
    h = views[LYNX]["holdout"]
    t = tuning_rows(meta, h)
    g = views[LYNX]["gallery"]
    # Alternate identities by tuning-set frequency. Use only new photos for calibration.
    counts = (
        t.groupby("identity", sort=True)
        .size()
        .sort_values(ascending=False, kind="stable")
    )
    cal_ids = counts.index[::2]
    cal = t[t.identity.isin(cal_ids)].reset_index(drop=True)
    train = pd.concat(
        [
            g[~g.identity.isin(h.identity) & ~g.identity.isin(cal_ids)],
            t[~t.identity.isin(cal_ids)],
        ],
        ignore_index=True,
    )
    sets = [set(f.identity) for f in (train, cal, h)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    manifest = pd.concat(
        [
            d[["image_id", "identity", "orientation", "role"]].assign(partition=tag)
            for tag, d in (("train", train), ("cal", cal), ("holdout", h))
        ]
    )
    assert manifest.image_id.is_unique
    manifest.to_csv(OUT / "split.csv", index=False)
    a, b = candidates(train), candidates(cal)
    ya, yb = truth(train, a), truth(cal, b)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    model.fit(a[FEATURES], ya)

    def scores(pairs):
        return {
            "cosine": pairs.miew_ft_cos.to_numpy(),
            "verifier": model.decision_function(pairs[FEATURES]),
        }

    cal_scores = scores(b)
    limits = {k: cutoff(v, yb) for k, v in cal_scores.items()}
    params = {
        "features": FEATURES,
        "mean": model[0].mean_.tolist(),
        "scale": model[0].scale_.tolist(),
        "coef": model[1].coef_[0].tolist(),
        "intercept": model[1].intercept_[0],
        "thresholds": limits,
    }
    (OUT / "model.json").write_text(json.dumps(params, indent=2) + "\n")

    p = candidates(h)
    assert len(p) == 3432
    labels = h.identity.to_numpy()
    src = (
        pd.read_csv(
            ROOT / "experiments/lynx_patch_matching/run/partitions.csv",
            dtype={"image_id": str},
        )
        .set_index("image_id")
        .loc[h.image_id]
    )
    assert np.array_equal(labels, src.identity)
    base = src.lightglue_plus_hardnet_10.to_numpy()
    same = labels[:, None] == labels
    old = base[:, None] == base
    report = {
        "splits": {
            k: {
                "images": len(d),
                "ids": d.identity.nunique(),
                "pairs": len(f),
                "true": int(truth(d, f).sum()),
            }
            for k, d, f in (("train", train, a), ("cal", cal, b), ("holdout", h, p))
        },
        "baseline_ari": adjusted_rand_score(labels, base),
        "baseline_groups": len(set(base)),
    }
    predictions = h[["image_id", "identity", "orientation"]].assign(base=base)
    yh = truth(h, p)
    p["same_identity"] = yh
    p["image_a"], p["image_b"] = h.image_id.to_numpy()[p.i], h.image_id.to_numpy()[p.j]
    macro_mask = ~h.identity.isin(h.identity.value_counts().head(2).index)
    report["baseline_without_two"] = adjusted_rand_score(
        labels[macro_mask], base[macro_mask]
    )
    for key, score in scores(p).items():
        pred, accepted = merge(base, p, score, limits[key])
        predictions[key] = pred
        new = pred[:, None] == pred
        assert (new | ~old).all()
        added = np.triu(new & ~old, 1)
        p[key + "_score"] = score
        p[key + "_merge"] = p.index.isin(accepted)
        unknown = h.orientation.eq("unknown").to_numpy()
        any_unknown = unknown[:, None] | unknown
        report[key] = {
            "threshold": limits[key],
            "calibration": pair_counts(cal_scores[key], limits[key], yb),
            "holdout": pair_counts(score, limits[key], yh),
            "ap": average_precision_score(yh, score),
            "unknown_pair_scores": pair_counts(
                score[p.unknown], limits[key], yh[p.unknown]
            ),
            "ari": adjusted_rand_score(labels, pred),
            "groups": len(set(pred)),
            "merges": len(accepted),
            "seed_tp": int(yh[accepted].sum()),
            "seed_fp": int((~yh[accepted]).sum()),
            "added_tp": int((added & same).sum()),
            "added_fp": int((added & ~same).sum()),
            "added_unknown_tp": int((added & same & any_unknown).sum()),
            "added_unknown_fp": int((added & ~same & any_unknown).sum()),
            "ari_without_two": adjusted_rand_score(
                labels[macro_mask], pred[macro_mask]
            ),
        }
    test = views[LYNX]["test"].assign(role="test")
    best_csv = (
        ROOT
        / "experiments/post40/turtles/competition_hardnet2/submission_turtle_hardnet_second.csv"
    )
    test_base = (
        pd.read_csv(best_csv, dtype=str)
        .set_index("image_id")
        .loc[test.image_id, "cluster"]
        .to_numpy()
    )
    test_pairs = candidates(test)
    test_edges = []
    report["test"] = {
        "images": len(test),
        "candidates": len(test_pairs),
        "base_groups": len(set(test_base)),
    }
    for key, score in scores(test_pairs).items():
        result, chosen = merge(test_base, test_pairs, score, limits[key])
        added = np.triu(
            (result[:, None] == result) & (test_base[:, None] != test_base), 1
        )
        report["test"][key] = {
            "merges": len(chosen),
            "added_pairs": int(added.sum()),
            "groups": len(set(result)),
        }
        subset = test_pairs.iloc[chosen]
        test_edges.append(
            pd.DataFrame(
                {
                    "method": key,
                    "image_a": test.image_id.to_numpy()[subset.i],
                    "image_b": test.image_id.to_numpy()[subset.j],
                    "score": score[chosen],
                }
            )
        )
    pd.concat(test_edges, ignore_index=True).to_csv(
        OUT / "test_merges.csv", index=False
    )
    predictions.to_csv(OUT / "predictions.csv", index=False)
    p.to_csv(OUT / "pairs.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
