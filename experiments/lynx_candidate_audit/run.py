"""Measure MiewID candidate coverage and true-edge connectivity on the lynx holdout."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import LYNX, OUTPUT, ROOT, splits

OUT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "experiments/lynx_patch_matching/run"


def vectors(role, rows):
    with np.load(OUTPUT / "embeddings" / LYNX / f"{role}_miew_ft.npz") as f:
        ix = pd.Index(f["image_ids"]).get_indexer(rows.image_id)
        assert min(ix) >= 0
        v = f["vectors"][ix]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def rank(similarity, eligible):
    """One-based directed rank. Excluded pairs receive a sentinel above all ranks."""
    order = np.argsort(-np.where(eligible, similarity, -np.inf), kind="stable", axis=1)
    ranks = np.argsort(order, axis=1) + 1
    return np.where(eligible, ranks, similarity.shape[1] + 1)


def equality(labels):
    return labels[:, None] == labels


def main():
    _, _, views = splits()
    h, g = (views[LYNX][r] for r in ("holdout", "gallery"))
    assert set(h.image_id).isdisjoint(g.image_id)
    hv, gv = vectors("holdout", h), vectors("gallery", g)
    identity, side = h.identity.to_numpy(), h.orientation.to_numpy()
    prediction = pd.read_csv(ARCHIVE / "partitions.csv", dtype={"image_id": str})
    prediction = prediction.set_index("image_id").loc[h.image_id]
    assert np.array_equal(prediction.identity, identity)
    current = prediction.lightglue_plus_hardnet_10.to_numpy()
    same = equality(identity)
    other = ~np.eye(len(h), dtype=bool)
    repeated = (same & other).any(axis=1)
    known_side = np.isin(side, ["left", "right"])
    ranks = rank(hv @ hv.T, other)
    side_ranks = rank(hv @ hv.T, other & equality(side) & known_side[:, None])
    gallery_same = identity[:, None] == g.identity.to_numpy()
    gallery_ranks = rank(hv @ gv.T, np.ones_like(gallery_same))
    queries = h[["image_id", "identity", "orientation"]].copy()
    for name, matrix, positives in [
        ("gallery", gallery_ranks, gallery_same),
        ("holdout", ranks, same & other),
        ("same_flank", side_ranks, same & other),
    ]:
        best = np.where(positives, matrix, matrix.shape[1] + 1).min(axis=1)
        queries[name + "_first_rank"] = pd.array(
            [x if x <= matrix.shape[1] else None for x in best], dtype="Int64"
        )
    queries.to_csv(OUT / "queries.csv", index=False)
    report = {"current_ari": adjusted_rand_score(identity, current)}
    for name in ("gallery", "holdout", "same_flank"):
        r = queries[name + "_first_rank"].dropna()
        report[name] = {
            "eligible": len(r),
            **{f"hits_at_{k}": int((r <= k).sum()) for k in (1, 5, 12, 20)},
        }

    excluded = h.identity.value_counts().head(2).index.tolist()
    keep = ~h.identity.isin(excluded).to_numpy()
    report["two_largest"] = excluded
    report["remaining_images"] = int(keep.sum())
    report["current_ari_without_two"] = adjusted_rand_score(
        identity[keep], current[keep]
    )
    smaller_ranks = rank((hv[keep] @ hv[keep].T), other[np.ix_(keep, keep)])
    truth_small = equality(identity[keep])
    _, small_oracle = connected_components(
        truth_small & ((smaller_ranks <= 20) | (smaller_ranks.T <= 20)), directed=False
    )
    report["oracle_ari_without_two_rebuilt"] = adjusted_rand_score(
        identity[keep], small_oracle
    )
    report["eligible_without_two"] = int((keep & repeated).sum())
    report["hits20_without_two"] = int(
        (queries.loc[keep, "holdout_first_rank"] <= 20).sum()
    )
    stages = []
    for name, matrix, k in [
        ("same_flank_12", side_ranks, 12),
        ("same_flank_20", side_ranks, 20),
        ("all_views_12", ranks, 12),
        ("all_views_20", ranks, 20),
    ]:
        edges = (matrix <= k) | (matrix.T <= k)
        true_edges = edges & same
        _, oracle = connected_components(true_edges, directed=False)
        conn = equality(oracle)
        assert not (conn & ~same).any()
        stages.append(
            {
                "graph": name,
                "candidates": np.triu(edges, 1).sum(),
                "true_candidates": np.triu(true_edges, 1).sum(),
                "recovered_true_pairs": np.triu(conn, 1).sum(),
                "true_pairs": np.triu(same, 1).sum(),
                "oracle_ari": adjusted_rand_score(identity, oracle),
                "connected_ids": sum(
                    len(set(oracle[identity == i])) == 1 for i in np.unique(identity)
                ),
            }
        )
    pd.DataFrame(stages).to_csv(OUT / "oracle.csv", index=False)

    # Trace the actual production second pass from archived pair scores.
    images = pd.read_csv(ARCHIVE / "images.csv", dtype={"image_id": str}).query(
        "role == 'holdout'"
    )
    assert images.image_id.tolist() == h.image_id.tolist()
    pairs = (
        pd.read_csv(ARCHIVE / "scores_lightglue.csv").query("role == 'holdout'").copy()
    )
    a, b = (pairs[col].to_numpy() - images.idx.min() for col in ("i", "j"))
    old_edges = (side_ranks <= 12) | (side_ranks.T <= 12)
    assert set(zip(a, b)) == set(zip(*np.where(np.triu(old_edges, 1))))
    cutoff = json.loads((ARCHIVE / "lightglue_metrics.json").read_text())[
        "lightglue_plus_hardnet_10"
    ]["threshold"]
    above = (
        np.log1p(pairs.lg) + 0.25 * np.log1p(pairs.hardnet_10)
    ).to_numpy() >= cutoff
    baseline = prediction.baseline.to_numpy()
    open_true = same[a, b] & (baseline[a] != baseline[b])
    lost = current[a] != current[b]
    report["production"] = {
        "true_candidates": int(same[a, b].sum()),
        "initially_separate_true": int(open_true.sum()),
        "below_cutoff": int((open_true & ~above).sum()),
        "above_cutoff": int((open_true & above).sum()),
        "above_still_separate": int((open_true & above & lost).sum()),
        "below_still_separate": int((open_true & ~above & lost).sum()),
    }
    missed = np.triu(same & ~equality(current), 1)
    report["missed_pairs"] = {
        "total": int(missed.sum()),
        "same_flank": int((missed & equality(side) & known_side[:, None]).sum()),
        "opposite_flanks": int(
            (missed & ~equality(side) & known_side[:, None] & known_side).sum()
        ),
        "with_other_view": int((missed & ~(known_side[:, None] & known_side)).sum()),
    }
    report["current_false_pairs"] = int(np.triu(equality(current) & ~same, 1).sum())
    by_id = queries.groupby("identity").agg(
        images=("image_id", "size"),
        hits20=("holdout_first_rank", lambda r: int((r <= 20).sum())),
    )
    by_id.to_csv(OUT / "by_identity.csv")
    report["macro_holdout_hit20"] = (by_id.hits20 / by_id.images)[
        by_id.images > 1
    ].mean()
    assert repeated.sum() == report["holdout"]["eligible"]
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(pd.DataFrame(stages).to_string(index=False))


if __name__ == "__main__":
    main()
