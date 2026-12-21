"""Post-hoc direct maximum weak-clique checks with original triplet thresholds."""

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from study import BOTH, DEST, META, challenge_group, size_limit


def run():
    g = pd.read_csv(DEST / "identity_folds.csv").set_index("identity")
    lim = pd.read_csv(DEST / "limits.csv", dtype={"rotation": str})
    group, anchors = challenge_group()
    records = []
    limits = []
    scores = {}
    for rotation in range(3):
        held = g.index[g.part == (rotation + 2) % 3]
        with np.load(DEST / f"held_{rotation}_{BOTH}.npz") as saved:
            ids = pd.Index(saved["ids"])
            mat = saved["scores"]
        dst = ids.get_indexer(group)
        assert dst.min() >= 0
        with np.load(DEST / "competition_scores.npz") as data:
            assert (
                np.max(
                    np.abs(mat[np.ix_(dst, dst)] - data[f"rotation{rotation}_{BOTH}"])
                )
                < 1e-8
            )
        for scope in ["all", "distinct_days"]:
            cut = lim[
                (lim.rotation == str(rotation))
                & (lim["view"] == BOTH)
                & (lim.scope == scope)
            ].threshold.iloc[0]
            for name in held:
                keys = ids[META.identity.loc[ids] == name]
                dates = META.date.loc[keys].to_numpy()
                different = (
                    (dates[:, None] != dates[None, :])
                    & pd.notna(dates[:, None])
                    & pd.notna(dates[None, :])
                )
                if len(keys) < 3 or (
                    scope == "distinct_days" and pd.Series(dates).nunique() < 3
                ):
                    continue
                ix = ids.get_indexer(keys)
                weak = mat[np.ix_(ix, ix)] < cut
                if scope == "distinct_days":
                    weak &= different
                np.fill_diagonal(weak, False)
                graph = nx.from_numpy_array(weak)
                cliques = list(nx.find_cliques(graph))
                best = max(cliques, key=len)
                witness = keys[np.sort(best)]
                bad = sum(
                    weak[x, y] & weak[x, z] & weak[y, z]
                    for x, y, z in combinations(range(len(keys)), 3)
                )
                records.append(
                    {
                        "rotation": rotation,
                        "scope": scope,
                        "identity": name,
                        "photos": len(keys),
                        "days": pd.Series(dates).nunique(),
                        "threshold": cut,
                        "weak_pairs": weak.sum() // 2,
                        "largest_clique": len(best),
                        "bad_triplets": bad,
                        "witness": " ".join(map(str, witness)),
                    }
                )
            arr = mat[np.ix_(dst, dst)] - cut
            d = META.date.loc[group].to_numpy()
            if scope == "distinct_days":
                arr[
                    (d[:, None] == d[None, :])
                    | ~pd.notna(d[:, None])
                    | ~pd.notna(d[None, :])
                ] = 1.0
            scores[rotation, scope] = arr.copy()
            res = size_limit(arr, 0, 4, anchors)
            res["witness"] = " ".join(map(str, group[res.pop("witness")]))
            limits.append(dict(rotation=str(rotation), scope=scope, **res))
    for scope in ["all", "distinct_days"]:
        matrices = np.stack([scores[r, scope] for r in range(3)])
        for method, arr in [
            ("any_model", matrices.max(axis=0)),
            ("all_models", matrices.min(axis=0)),
        ]:
            res = size_limit(arr, 0, 4, anchors)
            res["witness"] = " ".join(map(str, group[res.pop("witness")]))
            limits.append(dict(rotation=method, scope=scope, **res))
    record = pd.DataFrame(records)
    record.to_csv(DEST / "largest_weak_held.csv", index=False)
    weak = pd.DataFrame(limits)
    weak.to_csv(DEST / "allow_three_test.csv", index=False)
    source = pd.read_csv(DEST / "summary.csv")
    for scope, v in record.groupby("scope"):
        prior = source[(source["view"] == BOTH) & (source.scope == scope)].iloc[0]
        assert (
            len(v) == v.identity.nunique() == prior.held_animals
            and v.bad_triplets.sum() == prior.bad_triplets
            and (v.largest_clique >= 3).sum() == prior.bad_animals
        )
    print(record.groupby(["scope", "largest_clique"]).size().to_string(), flush=True)


if __name__ == "__main__":
    run()
