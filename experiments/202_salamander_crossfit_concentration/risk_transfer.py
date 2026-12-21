"""Estimate a conditional upper bound for the actual 149 cut using only the cross-fitted scores."""

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from compact_bounds import class_masks, upper_bound

from experiments.graphs import META, OUT
from experiments.salamander_concentration_pairs import ari
from experiments.salamander_identity_concentration import SOURCE, challenge_group

DEST = Path(__file__).resolve().parent


def main():
    group, anchors = challenge_group()
    scores = np.load(DEST / "competition_scores.npz")
    np.testing.assert_array_equal(group, scores["ids"])
    fits = pd.read_csv(DEST / "limits.csv", dtype={"rotation": str}).query(
        "view=='body_pigment_glands'"
    )
    physical = pd.read_csv(
        OUT / "196_salamander_capture_alignment" / "transfer_input_edges.csv.gz"
    )
    supported = physical.loc[
        physical.a.isin(group) & physical.b.isin(group), ["a", "b"]
    ].drop_duplicates()
    fixed = [
        tuple(map(int, group.get_indexer([a, b])))
        for a, b in supported.itertuples(index=False, name=None)
    ]
    assert len(fixed) == 1
    source = pd.read_csv(SOURCE / "test_partitions.csv").set_index("image_id")
    labels = source.loc[group, "107_archived149"].to_numpy()[None, :]
    kept = sum(comb(int(n), 2) for n in pd.Series(labels[0]).value_counts())
    stats = pd.read_csv(SOURCE / "backgrounds.csv").query(
        "method=='calibrated' and comparison!='actual_test_old'"
    )
    observed = {
        stage: sum(comb(int(n), 2) for n in source.drop(group)[stage].value_counts())
        for stage in ("107", "146")
    }
    outcomes, sensitivities = [], []
    for scope, allowed in [
        ("all", 2),
        ("all", 3),
        ("distinct_days", 2),
        ("distinct_days", 3),
    ]:
        support = []
        for r in range(3):
            cutoff = fits[
                (fits.rotation == str(r)) & (fits.scope == scope)
            ].threshold.item()
            support.append(scores[f"rotation{r}_body_pigment_glands"] >= cutoff)
        weak = ~np.any(support, axis=0)
        if scope == "distinct_days":
            dates = META.date.loc[group].to_numpy()
            weak &= dates[:, None] != dates[None, :]
        masks, pair_cost, cut_cost = class_masks(
            weak, allowed, anchors, fixed, labels[0]
        )
        bounds = [
            upper_bound(masks, cost, len(group))[0] for cost in (pair_cost, cut_cost)
        ]
        total, lost = bounds
        outcomes.append(
            {
                "scope": scope,
                "allowed": allowed,
                "classes": len(masks),
                "true_upper": total,
                "cut_upper": lost,
                "removed": comb(52, 2) - kept,
            }
        )
        print(outcomes[-1], flush=True)
        for stage, p in observed.items():
            for env in stats.itertuples():
                correct = round(p * env.joint_pairs / env.predicted_pairs)
                true = np.arange(1, total + 1)
                for cross in (0, 52, 260, 520, 1040):
                    truth = env.true_pairs + true + cross
                    old = ari(689, truth, p + comb(52, 2), correct + true)
                    after = ari(
                        689,
                        truth,
                        p + kept,
                        correct + true - np.minimum(lost, true - len(fixed)),
                    )
                    delta = (after - old) / 4
                    sensitivities.append(
                        {
                            "scope": scope,
                            "allowed": allowed,
                            "stage": stage,
                            "panel": env.comparison,
                            "outside_predicted": p,
                            "cross": cross,
                            "macro_lower": delta.min(),
                        }
                    )
        pd.DataFrame(outcomes).to_csv(DEST / "risk_bounds.csv", index=False)
        pd.DataFrame(sensitivities).to_csv(DEST / "risk_contexts.csv", index=False)


if __name__ == "__main__":
    main()
