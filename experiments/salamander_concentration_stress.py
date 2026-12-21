"""Measure how much longitudinal heterogeneity the image-only concentration bound permits."""

from itertools import combinations
from math import comb

import networkx as nx
import numpy as np
import pandas as pd

from experiments.graphs import META, OUT
from experiments.salamander_identity_concentration import (
    DEST,
    SOURCE,
    challenge_group,
    size_limit,
)


def independent_size(weak):
    graph = nx.from_numpy_array(np.triu(weak, 1))
    return max(len(c) for c in nx.find_cliques(graph))


def known_animals(ids, weak, roles):
    held = set(roles.loc[roles.role.isin(["control", "target"]), "identity"])
    frame = META.loc[ids]
    rows = []
    for name, g in frame.loc[frame.identity.isin(held)].groupby("identity"):
        if len(g) < 2:
            continue
        ix = ids.get_indexer(g.index)
        block = weak[np.ix_(ix, ix)]
        days = g.date.fillna("").to_numpy()
        dated = days != ""
        diff_days = days[:, None] != days[None, :]
        cross = block & diff_days & dated[:, None] & dated[None, :]
        unique_days = g.date.dropna().nunique()
        rows.append(
            {
                "identity": name,
                "photos": len(g),
                "dates": unique_days,
                "years": g.date.dropna().str[:4].nunique(),
                "mutually_weak": independent_size(block),
                "mutually_weak_distinct_days": independent_size(cross),
                "eligible_triples": comb(len(g), 3) if len(g) >= 3 else 0,
                "distinct_day_triples": sum(
                    len(set(days[list(sub)])) == 3 and "" not in days[list(sub)]
                    for sub in combinations(range(len(g)), 3)
                ),
            }
        )
    return pd.DataFrame(rows)


def removal_limit(cluster, bound, total):
    counts = pd.Series(cluster).value_counts().to_numpy()
    n = len(cluster)
    change = comb(n, 2) - sum(comb(int(c), 2) for c in counts)
    # Each removed true relation touches a photo outside the largest retained part.
    outside = sum(min(bound - 1, n - int(c)) * int(c) for c in counts[1:])
    # All photos together count each removed relation twice.
    degree = sum(min(bound - 1, n - int(c)) * int(c) for c in counts) // 2
    return change, min(change, total, outside, degree)


def main():
    group, anchors = challenge_group()
    data = np.load(SOURCE / "pair_model.npz")
    ids, values = pd.Index(data["ids"]), data["values"]
    limits = pd.read_csv(DEST / "limits.csv")
    thresholds = (
        limits.query("size == 3 and quantile == 0")
        .sort_values("fold")
        .threshold.to_numpy()
    )
    assert len(thresholds) == 3
    # The thresholds are round tripped from CSV; explicitly preserve equality at stored scoring precision.
    weak = np.all(values < thresholds.astype(np.float32)[:, None, None], axis=0)
    roles = pd.read_csv(OUT / "151_salamander_connected_recaptures" / "splits.csv.gz")
    baseline = known_animals(ids, weak, roles)
    baseline.to_csv(DEST / "held_longitudinal.csv", index=False)
    positions = ids.get_indexer(group)
    partitions = (
        pd.read_csv(SOURCE / "test_partitions.csv").set_index("image_id").loc[group]
    )
    result = []
    for allowed in (2, 3, 4, 5, 6, 8, 10, 15):
        fit = size_limit(
            (~weak[np.ix_(positions, positions)]).astype(float),
            0.5,
            allowed + 1,
            anchors,
        )
        witness = fit.pop("witness")
        row = dict(
            permitted_weak_views=allowed,
            **fit,
            witness=" ".join(map(str, group[witness])),
        )
        for method in ("two_names", "calibrated", "archived149"):
            x = partitions["107_" + method].to_numpy()
            y = partitions["146_" + method].to_numpy()
            assert np.array_equal(x[:, None] == x[None, :], y[:, None] == y[None, :])
            row[method + "_removed"], row[method + "_true_upper"] = removal_limit(
                x, fit["bound"], fit["true_pair_upper"]
            )
        result.append(row)
    result = pd.DataFrame(result)
    result.to_csv(DEST / "stress.csv", index=False)
    print(
        result.drop(
            columns=["witness", "solver_status", "feasible", "clique_constraints"]
        ).to_string(index=False)
    )
    primary = baseline.query("photos >= 3")
    print(
        "held",
        len(primary),
        "distinct days",
        sum(primary.dates >= 3),
        "cross-year",
        sum(primary.years >= 2),
        "violations",
        sum(primary.mutually_weak >= 3),
        "worst",
        primary.mutually_weak.max(),
        "cross-date violations",
        sum(primary.mutually_weak_distinct_days >= 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
