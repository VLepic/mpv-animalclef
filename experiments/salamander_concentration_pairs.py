"""Upper-bound same-animal relations lost in a partition over all feasible visual groups."""

from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_array

from experiments.graphs import OUT
from experiments.salamander_identity_concentration import DEST, SOURCE, challenge_group


def has_clique(nodes, size, adjacency):
    if size == 1:
        return bool(nodes)
    while nodes.bit_count() >= size:
        bit = nodes & -nodes
        nodes ^= bit
        if has_clique(nodes & adjacency[bit.bit_length() - 1], size - 1, adjacency):
            return True
    return False


def feasible_classes(weak, allowed, anchors, physical, predictions):
    n = len(weak)
    adjacency = [sum(1 << int(i) for i in np.flatnonzero(row)) for row in weak]
    for i in range(n):
        adjacency[i] &= ~(1 << i)
    mask_names = sum(1 << int(a) for a in anchors)
    required = [(1 << i) | (1 << j) for i, j in physical]
    sets, costs, incidence_row, incidence_col = [], [], [], []

    def search(group, used, start, lost):
        for v in range(start, n):
            mask = used | (1 << v)
            if (mask & mask_names) == mask_names or has_clique(
                used & adjacency[v], allowed, adjacency
            ):
                continue
            members = group + [v]
            new_lost = lost + (predictions[:, group] != predictions[:, v, None]).sum(
                axis=1
            )
            if all((mask & pair) in (0, pair) for pair in required):
                col = len(sets)
                sets.append(choose2(len(members)))
                costs.append(new_lost)
                incidence_row.extend(members)
                incidence_col.extend([col] * len(members))
            search(members, mask, v + 1, new_lost)

    search([], 0, 0, np.zeros(len(predictions), dtype=int))
    matrix = coo_array(
        (np.ones(len(incidence_col)), (incidence_row, incidence_col)),
        shape=(n, len(sets)),
    ).tocsc()
    return matrix, np.column_stack((sets, costs)).T


def choose2(n):
    return n * (n - 1) // 2


def ari(n, true, predicted, joint):
    expected = true * predicted / choose2(n)
    return (joint - expected) / ((true + predicted) / 2 - expected)


def main():
    group, anchors = challenge_group()
    data = np.load(SOURCE / "pair_model.npz")
    ix = pd.Index(data["ids"]).get_indexer(group)
    limits = pd.read_csv(DEST / "limits.csv")
    thresholds = (
        limits.query("size == 3 and quantile == 0")
        .sort_values("fold")
        .threshold.to_numpy()
    )
    values = data["values"][:, ix][:, :, ix]
    weak = np.all(values < thresholds.astype(np.float32)[:, None, None], axis=0)
    physical = pd.read_csv(
        OUT / "196_salamander_capture_alignment" / "transfer_input_edges.csv.gz"
    )
    physical = physical.loc[
        physical.a.isin(group) & physical.b.isin(group), ["a", "b"]
    ].drop_duplicates()
    fixed = [
        tuple(map(int, group.get_indexer([a, b])))
        for a, b in physical.itertuples(index=False, name=None)
    ]
    assert len(fixed) == 1
    partition = (
        pd.read_csv(SOURCE / "test_partitions.csv").set_index("image_id").loc[group]
    )
    methods = ("two_names", "calibrated", "archived149")
    labels = np.stack([partition["107_" + method].to_numpy() for method in methods])
    assert all((labels[:, a] == labels[:, b]).all() for a, b in fixed)
    backgrounds = pd.read_csv(SOURCE / "backgrounds.csv").query(
        "method=='calibrated' and comparison!='actual_test_old'"
    )
    all_partitions = pd.read_csv(SOURCE / "test_partitions.csv").set_index("image_id")
    outside = all_partitions.drop(group)
    outside_counts = {
        stage: sum(comb(int(n), 2) for n in outside[stage].value_counts())
        for stage in ("107", "146")
    }
    saved, envelopes, certificates = [], [], []
    for allowed in (2, 3):
        matrix, cost = feasible_classes(weak, allowed, anchors, fixed, labels)
        print("feasible classes", allowed, matrix.shape, flush=True)
        for i, method in enumerate(("all_pairs", *methods)):
            fit = linprog(
                -cost[i],
                A_eq=matrix,
                b_eq=np.ones(len(group)),
                bounds=(0, None),
                method="highs",
            )
            assert fit.success
            # Reconstruct a feasible upper-bound certificate directly, including solver tolerance.
            dual = -fit.eqlin.marginals
            short = max(0.0, float(np.max(cost[i] - matrix.T @ dual)))
            upper = int(np.floor(np.sum(dual + short) + 1e-6))
            certificates.extend(
                {
                    "permitted_weak_views": allowed,
                    "method": method,
                    "photo": int(key),
                    "weight": float(w + short),
                }
                for key, w in zip(group, dual, strict=True)
            )
            saved.append(
                {
                    "permitted_weak_views": allowed,
                    "method": method,
                    "classes": matrix.shape[1],
                    "relaxation": -fit.fun,
                    "dual_slack_correction": short,
                    "integer_upper": upper,
                }
            )
            if i == 0:
                max_true = upper
                continue
            n = 689
            kept = sum(comb(int(k), 2) for k in pd.Series(labels[i - 1]).value_counts())
            for env in backgrounds.itertuples():
                contexts = [("measured", env.predicted_pairs, env.joint_pairs)]
                for stage, predicted in outside_counts.items():
                    transferred = round(
                        predicted * env.joint_pairs / env.predicted_pairs
                    )
                    contexts.append(("test_" + stage, predicted, transferred))
                for source, predicted, intersection in contexts:
                    for crosses in (0, 52, 260, 520, 1040):
                        total = np.arange(len(fixed), max_true + 1)
                        largest_loss = np.minimum(total - len(fixed), upper)
                        truth = env.true_pairs + total + crosses
                        base = ari(
                            n, truth, predicted + comb(52, 2), intersection + total
                        )
                        after = ari(
                            n,
                            truth,
                            predicted + kept,
                            intersection + total - largest_loss,
                        )
                        change = (after - base) / 4
                        worst = change.argmin()
                        envelopes.append(
                            {
                                "permitted_weak_views": allowed,
                                "method": method,
                                "background": env.comparison,
                                "outside": source,
                                "outside_predicted": predicted,
                                "outside_joint": intersection,
                                "cross_true_pairs": crosses,
                                "removed": comb(52, 2) - kept,
                                "worst_group_truth": int(total[worst]),
                                "worst_loss": int(largest_loss[worst]),
                                "macro_lower": change[worst],
                            }
                        )
        pd.DataFrame(certificates).to_csv(DEST / "dual_weights.csv", index=False)
        pd.DataFrame(saved).to_csv(DEST / "pair_bounds.csv", index=False)
        pd.DataFrame(envelopes).to_csv(DEST / "context_bounds.csv", index=False)


if __name__ == "__main__":
    main()
