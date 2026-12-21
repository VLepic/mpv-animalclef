"""Publish the maximum mutually weak photo set and show its support matrix."""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from experiments.graphs import META
from experiments.salamander_identity_concentration import DEST, SOURCE, challenge_group


def main():
    group, _ = challenge_group()
    data = np.load(SOURCE / "pair_model.npz")
    ix = pd.Index(data["ids"]).get_indexer(group)
    scores = data["values"][:, ix][:, :, ix]
    cutoffs = (
        pd.read_csv(DEST / "limits.csv")
        .query("size==3 and quantile==0")
        .sort_values("fold")
    )
    strong = scores >= cutoffs.threshold.to_numpy(np.float32)[:, None, None]
    weak = ~np.any(strong, axis=0)
    graph = nx.from_numpy_array(np.triu(weak, 1))
    clique = sorted(
        min(
            (tuple(sorted(q)) for q in nx.find_cliques(graph)),
            key=lambda q: (-len(q), q),
        )
    )
    assert len(clique) == 38 and all(weak[a, b] for a, b in combinations(clique, 2))
    order = clique + sorted(set(range(len(group))) - set(clique))
    identifiers = group[order]
    table = META.loc[identifiers, ["date", "orientation"]].copy()
    table["in_mutually_weak_set"] = np.arange(len(group)) < len(clique)
    table.index.name = "image_id"
    table.to_csv(DEST / "witness_38.csv")
    support = np.any(strong, axis=0)
    rows = []
    for a, b in combinations(range(len(group)), 2):
        rows.append(
            {
                "image_a": group[a],
                "image_b": group[b],
                "fold0": bool(strong[0, a, b]),
                "fold1": bool(strong[1, a, b]),
                "fold2": bool(strong[2, a, b]),
            }
        )
    pd.DataFrame(rows).to_csv(DEST / "witness_pair_support.csv", index=False)
    grid = support[np.ix_(order, order)].astype("int8")
    np.fill_diagonal(grid, 2)
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.imshow(
        grid,
        cmap=ListedColormap(["#f6f5f0", "#215e80", "#b8b8b8"]),
        vmin=0,
        vmax=2,
        interpolation="nearest",
    )
    ax.add_patch(
        plt.Rectangle(
            (-0.5, -0.5), 38, 38, fill=False, edgecolor="#a33d1f", linewidth=2
        )
    )
    ax.set_title("Podpora páru podle těla, pigmentu a pórů")
    ticks = [0, 9, 19, 29, 37, 44, 51]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks])
    ax.set_yticks(ticks, [str(i + 1) for i in ticks])
    ax.set_xlabel("Fotografie uvnitř skupiny 52")
    ax.set_ylabel("Fotografie ve stejném pořadí")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color="#215e80", label="Aspoň jeden model nad prahem"),
            Patch(
                facecolor="none",
                edgecolor="#a33d1f",
                label="38 vzájemně slabých fotografií",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
        borderaxespad=0,
        frameon=False,
    )
    fig.savefig(DEST / "podpora_dvojic.png", dpi=150)
    plt.close(fig)
    print(
        "strong",
        sum(row["fold0"] or row["fold1"] or row["fold2"] for row in rows),
        "weak set",
        len(clique),
        "dates",
        table.loc[table.in_mutually_weak_set, "date"].nunique(),
    )


if __name__ == "__main__":
    main()
