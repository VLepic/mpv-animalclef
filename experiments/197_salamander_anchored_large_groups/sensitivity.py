"""Exact whole-species ARI conditional on physical constraints, unknown dominance, and public sample."""

import numpy as np
import pandas as pd
from cuts import Frozen, atoms
from source import DEST, META, certify, sources, strict_edges


def choose2(n):
    return n * (n - 1) // 2


def counts(a):
    return sum(choose2(x) for x in np.unique(a, return_counts=True)[1])


def ari(n, true, pred, both):
    exp = true * pred / choose2(n)
    den = (true + pred) / 2 - exp
    return (both - exp) / den if den else 1.0


def subset_values(blocks, anchors):
    # All actual atom subsets within one predicted component indexed by mass and included anchor bit.
    val = {(0, 0): ()}
    for unit, idx in blocks:
        flag = sum(1 << j for j, k in enumerate(anchors) if k in unit)
        terms = {
            (mass + len(unit), used | flag): selection + (idx,)
            for (mass, used), selection in val.items()
            if (used | flag) != 3
        }
        val.update(terms)
    return val


def extremes(blocks, anchors, pred, k, minimize):
    # Compute exact best/worst lost majority pairs by dynamic programming across predicted clusters.
    best = {(0, 0): (0, ())}
    for g in np.unique(pred):
        inside = [(u, i) for i, u in enumerate(blocks) if pred[min(u)] == g]
        local = subset_values(inside, anchors)
        nxt = {}
        for (total, mask), (cost, used) in best.items():
            for (mass, tag), selected in local.items():
                flag = mask | tag
                if total + mass > k or flag == 3:
                    continue
                # Lost true = majority pairs minus within-component majority pairs, plus other true atom pairs.
                value = cost + choose2(mass)
                key = (total + mass, flag)
                old = nxt.get(key)
                if old is None or (value < old[0] if minimize else value > old[0]):
                    nxt[key] = (value, used + selected)
        best = nxt
    choices = [v for (size, flag), v in best.items() if size == k]
    assert choices
    return (min if minimize else max)(choices, key=lambda p: p[0])[1]


def cond_draw(blocks, anchors, k, rng):
    # Uniform over feasible K-photo sets. With one non-singleton direct unit use weighted atom subset counts.
    m = len(blocks)
    flags = [sum(1 << j for j, k in enumerate(anchors) if k in u) for u in blocks]
    shape = (m + 1, k + 1, 4)
    ways = np.zeros(shape, dtype=np.int64)
    ways[m, 0, :3] = 1
    for i in range(m - 1, -1, -1):
        w = len(blocks[i])
        ways[i] = ways[i + 1]
        if w <= k:
            for mask in range(3):
                if mask | flags[i] != 3:
                    ways[i, w:, mask] += ways[i + 1, : k + 1 - w, mask | flags[i]]

    def draw():
        left = k
        mask = 0
        sel = []
        for i, u in enumerate(blocks):
            w = len(u)
            take = (
                ways[i + 1, left - w, mask | flags[i]]
                if left >= w and mask | flags[i] != 3
                else 0
            )
            total = ways[i, left, mask]
            if take and rng.integers(total) < take:
                sel.append(i)
                left -= w
                mask |= flags[i]
        assert left == 0
        return sel

    return draw


def truth_labels(blocks, selected):
    n = sum(map(len, blocks))
    y = np.empty(n, int)
    sel = set(selected)
    for k, u in enumerate(blocks):
        y[list(u)] = 0 if k in sel else k + 1
    return y


def environments(keys, pops, stage, seed):
    out = []
    for j, (name, base) in enumerate(
        [
            ("new0", pops["base", "new0", stage]),
            ("new1", pops["base", "new1", stage]),
            ("uniform3", pops["density150", "uniform_3", "HDBSCAN"]),
        ]
    ):
        ids = np.random.default_rng(seed + j).choice(
            base.index.difference(keys), 689 - len(keys), replace=False
        )
        y = pd.factorize(META.identity.loc[ids])[0]
        z = pd.factorize(base.loc[ids])[0]
        out.append((name, y, z))
    return out


def group_statistics(y, z):
    return counts(y), counts(z), counts(y * (z.max() + 1) + z)


def sample():
    rng = np.random.default_rng(19779)
    pops = sources()
    stage = "107"
    all_preds = pd.read_csv(DEST / "test_partitions.csv").set_index("image_id")
    units = pd.read_csv(DEST / "test_members.csv").query("stage==107")
    keys = units.image_id.to_numpy()
    base = pops["base", "test", stage]
    old_names, same, _conf = certify(keys, base, strict_edges(), "group")
    m = Frozen()
    other_names, others, _ = certify(
        keys, base, m.extra.assign(coarse=1.0, fine=1.0), "group"
    )
    idx = {v: i for i, v in enumerate(keys)}
    anchors = [idx[v] for v in old_names]
    assert (
        len(anchors) == 2
        and len(set(old_names.values())) == 2
        and all(old_names[i] == q for i, q in other_names.items() if i in old_names)
    )
    blocks = atoms(keys, same | others)
    env = environments(keys, pops, stage, 197700)
    draws = []
    bounds = []
    outside = []
    K = [0, 8, 12, 20, 30, 40, 51]
    repeat = 512
    for name, p in all_preds.items():
        if not name.startswith("107_"):
            continue
        method = name.removeprefix("107_")
        pred = pd.factorize(p.loc[keys])[0]
        n = len(pred)
        assert all(len(set(pred[list(u)])) == 1 for u in blocks)
        drawsides = {frac: [] for frac in [1.0, 0.75, 0.5, 0.25]}
        random = np.random.default_rng(19787)
        for frac, rg in drawsides.items():
            for rep in range(repeat):
                envname, ey, ep = env[rep % len(env)]
                select = np.sort(random.choice(689, round(689 * frac), replace=False))
                tx = select[select < n]
                ex = select[select >= n] - n
                c0, c1, c2 = group_statistics(ey[ex], ep[ex])
                rg.append((envname, tx, c0, c1, c2, len(select)))
        for k in K:
            random_sets = cond_draw(blocks, anchors, k, rng)
            best = extremes(blocks, anchors, pred, k, False)
            worst = extremes(blocks, anchors, pred, k, True)
            for mode in ["random", "low_loss", "high_loss"]:
                proposals = [
                    truth_labels(
                        blocks,
                        random_sets()
                        if mode == "random"
                        else (best if mode == "low_loss" else worst),
                    )
                    for _ in range(repeat if mode == "random" else 1)
                ]
                for frac, samples in drawsides.items():
                    for rep, (context, tx, y0, p0, t0, nt) in enumerate(samples):
                        y = proposals[rep % len(proposals)][tx]
                        z = pred[tx]
                        true, added, saved = group_statistics(y, z)
                        target_old = choose2(len(tx))
                        removed = target_old - added
                        lost = true - saved
                        old = ari(nt, y0 + true, p0 + target_old, t0 + true)
                        new = ari(nt, y0 + true, p0 + added, t0 + saved)
                        d = (new - old) / 4
                        draws.append(
                            {
                                "method": method,
                                "K": k,
                                "placement": mode,
                                "fraction": frac,
                                "rep": rep,
                                "background": context,
                                "removed": removed,
                                "lost": lost,
                                "macro": d,
                            }
                        )
                        if frac == 1 and rep < 3 and mode in ["high_loss", "low_loss"]:
                            threshold = (
                                old * (0.5 - (y0 + true) / choose2(nt))
                                + (y0 + true) / choose2(nt)
                            ) * removed
                            bounds.append(
                                {
                                    "method": method,
                                    "K": k,
                                    "placement": mode,
                                    "background": context,
                                    "base_ari": old,
                                    "after_ari": new,
                                    "removed": removed,
                                    "lost": lost,
                                    "macro": d,
                                    "break_even_lost": threshold,
                                }
                            )
        actual = base.index.difference(keys)
        outside.append(
            {
                "method": method,
                "comparison": "actual_test_old",
                "photos": len(actual),
                "predicted_pairs": counts(base.loc[actual].to_numpy()),
                "true_pairs": np.nan,
                "joint_pairs": np.nan,
            }
        )
        for name, y, z in env:
            t, p, both = group_statistics(y, z)
            outside.append(
                {
                    "method": method,
                    "comparison": name,
                    "photos": len(y),
                    "predicted_pairs": p,
                    "true_pairs": t,
                    "joint_pairs": both,
                }
            )
    df = pd.DataFrame(draws)
    df.to_csv(DEST / "public_draws.csv.gz", index=False)
    stat = []
    for tag, v in df.groupby(["method", "K", "placement", "fraction"]):
        stat.append(
            dict(zip(["method", "K", "placement", "fraction"], tag))
            | {
                "reps": len(v),
                "mean": v.macro.mean(),
                "q05": v.macro.quantile(0.05),
                "median": v.macro.median(),
                "q95": v.macro.quantile(0.95),
                "minimum": v.macro.min(),
                "maximum": v.macro.max(),
                "positive": np.mean(v.macro > 1e-12),
                "negative": np.mean(v.macro < -1e-12),
                "zero": np.mean(v.macro.abs() <= 1e-12),
                "removed_mean": v.removed.mean(),
                "lost_mean": v.lost.mean(),
            }
        )
    pd.DataFrame(stat).to_csv(DEST / "public_sensitivity.csv", index=False)
    pd.DataFrame(bounds).to_csv(DEST / "ari_break_even.csv", index=False)
    pd.DataFrame(outside).to_csv(DEST / "backgrounds.csv", index=False)
    print("public draws", len(df), flush=True)


if __name__ == "__main__":
    sample()
