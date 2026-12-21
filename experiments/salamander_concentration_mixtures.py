"""Measure whether the real-image majority stress cases are compatible with sparse identities."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.graphs import META
from experiments.salamander_concentration_pairs import feasible_classes
from experiments.salamander_identity_concentration import DEST, SOURCE


def main():
    archive = np.load(SOURCE / "pair_model.npz")
    ids = pd.Index(archive["ids"])
    thresholds = (
        pd.read_csv(DEST / "limits.csv")
        .query("size==3 and quantile==0")
        .sort_values("fold")
        .threshold.to_numpy()
    )
    weak = np.all(
        archive["values"] < thresholds.astype(np.float32)[:, None, None], axis=0
    )
    cases = (
        pd.read_csv(SOURCE / "dominant_149.csv.gz")
        .query("stage==107 and photos==12 and active")
        .copy()
    )
    physical = pd.read_csv(
        SOURCE.parent
        / "196_salamander_capture_alignment"
        / "transfer_input_edges.csv.gz"
    )
    edges = list(map(tuple, physical[["a", "b"]].drop_duplicates().to_numpy()))
    cache = {}
    rows = []
    for case in cases.itertuples():
        photos = tuple(map(int, case.members.split()))
        if photos not in cache:
            member = set(photos)
            pos = {k: i for i, k in enumerate(photos)}
            inside = [(pos[a], pos[b]) for a, b in edges if a in member and b in member]
            linked = {}
            for a, b in edges:
                if (a in member) == (b in member):
                    continue
                q, r = (a, b) if a in member else (b, a)
                name = META.identity.at[r]
                if pd.notna(name):
                    linked.setdefault(q, set()).add(name)
            different = [
                (pos[a], pos[b])
                for a, b in combinations(sorted(linked), 2)
                if len(linked[a]) == len(linked[b]) == 1 and linked[a] != linked[b]
            ]
            assert different
            sub = ids.get_indexer(photos)
            w = weak[np.ix_(sub, sub)].copy()
            # Match the two-anchor constraint of the submitted case for comparable bounds.
            # Additional known-different pairs would only lower the upper bound.
            A, cost = feasible_classes(
                w, 2, different[0], inside, np.zeros((1, len(photos)))
            )
            solution = linprog(
                -cost[0],
                A_eq=A,
                b_eq=np.ones(len(photos)),
                bounds=(0, None),
                method="highs",
            )
            assert solution.success
            dual = -solution.eqlin.marginals
            short = max(0.0, float(np.max(cost[0] - A.T @ dual)))
            upper = int(np.floor(np.sum(dual + short) + 1e-6))
            real = META.identity.loc[list(photos)].value_counts().to_numpy()
            cache[photos] = (upper, sum(comb(int(n), 2) for n in real))
        bound, truth = cache[photos]
        rows.append(
            {
                "panel": case.panel,
                "case": case.case,
                "members": case.members,
                "photos": len(photos),
                "estimated_upper": bound,
                "true_pairs": truth,
                "removed": case.removed,
                "lost": case.lost,
                "macro": case.macro,
            }
        )
    pd.DataFrame(rows).to_csv(DEST / "real_mixtures.csv", index=False)
    d = pd.DataFrame(rows)
    print(
        "cases",
        len(d),
        "unique",
        len(cache),
        "harm",
        sum(d.macro < 0),
        "invalid",
        sum(d.estimated_upper < d.true_pairs),
    )
    print(d[["estimated_upper", "true_pairs", "lost"]].agg(["min", "median", "max"]))


if __name__ == "__main__":
    main()
