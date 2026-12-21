"""Audit every bridge of the actual 274-photo HSU lizard graph."""

import networkx as nx
import numpy as np
import pandas as pd

from experiments.all_species_astra.prepare import (
    EXPERIMENTS,
    BEST,
    LIZARD,
    META,
    OUT,
    additional,
    draw,
)


def graph():
    edges = pd.read_csv(EXPERIMENTS / "lizard_gps/pairs.csv").query("article_edge")
    g = nx.from_pandas_edgelist(edges, "left", "right")
    g.add_nodes_from(META.index[META.dataset == LIZARD])
    groups = list(nx.connected_components(g))
    assert len(groups) == BEST.loc[list(g)].nunique() and all(
        BEST.loc[list(c)].nunique() == 1 for c in groups
    )
    return g


def main():
    g = graph()
    cases = []
    rng = np.random.default_rng(551)
    bridges = sorted(tuple(sorted(e)) for e in nx.bridges(g))
    start = pd.read_csv(OUT / "queue.csv").case.max() + 1
    for case, idx in enumerate(rng.permutation(len(bridges)), start):
        a, b = bridges[idx]
        cut = g.copy()
        cut.remove_edge(a, b)
        left = list(nx.node_connected_component(cut, a))
        right = list(nx.node_connected_component(cut, b))
        base = pd.Series([0] * len(left) + [1] * len(right), index=left + right)
        xa, xb = additional(base, a, b), additional(base, b, a)
        cases.append(
            {
                "case": case,
                "role": "bridge",
                "species": LIZARD,
                "a": a,
                "b": b,
                "extra_a": xa,
                "extra_b": xb,
                "impact": len(left) * len(right),
            }
        )
        rows = [("A", a), ("B", b)]
        draw(case, rows, OUT / "pair")
        if xa is not None or xb is not None:
            draw(case, rows + [("A2", xa), ("B2", xb)], OUT / "context")
    pd.DataFrame(cases).to_csv(OUT / "bridges.csv", index=False)
    print(len(cases))


if __name__ == "__main__":
    main()
