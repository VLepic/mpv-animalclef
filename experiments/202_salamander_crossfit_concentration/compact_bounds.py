"""Price feasible identity classes against a small dual LP over the 52 photographs."""

from array import array

import numpy as np
from scipy.optimize import linprog

from experiments.salamander_concentration_pairs import has_clique


def class_masks(weak, allowed, anchors, physical, labels):
    n = len(weak)
    assert n <= 63
    weak_neighbors = [sum(1 << int(i) for i in np.flatnonzero(row)) for row in weak]
    same_part = [
        sum(1 << int(i) for i in np.flatnonzero(labels == label)) for label in labels
    ]
    distinct = sum(1 << int(i) for i in anchors)
    required = [(1 << a) | (1 << b) for a, b in physical]
    masks, totals, losses = array("Q"), array("H"), array("H")

    def visit(chosen, remaining, size, lost):
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            v = bit.bit_length() - 1
            added = chosen | bit
            if (added & distinct) == distinct or has_clique(
                chosen & weak_neighbors[v], allowed, weak_neighbors
            ):
                continue
            new_loss = lost + size - (chosen & same_part[v]).bit_count()
            if all((added & pair) in (0, pair) for pair in required):
                masks.append(added)
                totals.append(size * (size + 1) // 2)
                losses.append(new_loss)
            visit(added, remaining, size + 1, new_loss)

    visit(0, (1 << n) - 1, 0, 0)
    return (
        np.frombuffer(masks, dtype=np.uint64),
        np.frombuffer(totals, dtype=np.uint16),
        np.frombuffer(losses, dtype=np.uint16),
    )


def upper_bound(masks, cost, n):
    # The dual assigns one price to each photo and covers the cost of every feasible class.
    weights = np.zeros(n)
    active = np.array([], dtype=int)
    flags = np.arange(n, dtype=np.uint64)
    by_byte = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype("float64")
    nbytes = (n + 7) // 8
    packed = masks.astype("<u8", copy=False).view(np.uint8).reshape(-1, 8)
    rng = np.random.default_rng(20252)
    while True:
        padded = np.pad(weights, (0, 8 * nbytes - n)).reshape(nbytes, 8)
        lookup = padded @ by_byte.T
        residual = cost.astype("float64")
        for j in range(nbytes):
            residual -= lookup[j, packed[:, j]]
        worst = float(residual.max())
        certificate = min(weights.sum() + n * max(0.0, worst), float(cost.max()) * n)
        if worst <= 1e-8 or int(np.floor(certificate + 1e-6)) == int(
            np.floor(weights.sum() + 1e-6)
        ):
            return int(np.floor(certificate + 1e-6)), len(active), worst
        viol = np.flatnonzero(residual > 1e-8)
        k = min(512, len(viol))
        top = viol[np.argpartition(-residual[viol], k - 1)[:k]]
        sample = rng.choice(viol, size=k, replace=False)
        active = np.union1d(active, np.r_[top, sample])
        matrix = ((masks[active, None] >> flags) & 1).astype("float64")
        fit = linprog(
            np.ones(n),
            A_ub=-matrix,
            b_ub=-cost[active].astype("float64"),
            bounds=(0, None),
            method="highs",
        )
        assert fit.success
        weights = fit.x
