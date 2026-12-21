"""Constrained average linkage on frozen pore/pigment scores and truthful group-hidden anchors."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from source import DEST, META, OUT, certify, sources, strict_edges


class Frozen:
    def __init__(self):
        data = np.load(DEST / "pair_model.npz")
        self.ids = pd.Index(data["ids"])
        self.scores = data["values"]
        self.raw = data["pigment"]
        self.extra = pd.read_csv(
            OUT / "196_salamander_capture_alignment/direct_matches.csv"
        ).query("strict")

    def arrays(self, ii, folds=None):
        pos = self.ids.get_indexer(ii)
        assert pos.min() >= 0
        f = range(3) if folds is None else folds
        return np.median(
            [self.scores[k][np.ix_(pos, pos)] for k in f], axis=0
        ), self.raw[np.ix_(pos, pos)]


def atoms(keys, joins):
    par = list(range(len(keys)))
    idx = {v: i for i, v in enumerate(keys)}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for a, b in joins:
        i, j = find(idx[a]), find(idx[b])
        par[j] = i
    return [
        set(np.flatnonzero([find(i) == k for i in range(len(keys))]))
        for k in sorted({find(i) for i in range(len(keys))})
    ]


def split(keys, names, same, conflict, model):
    keys = np.asarray(keys)
    n = len(keys)
    zero = np.zeros(n, int)
    absent = {m: zero for m in ["calibrated", "two_names"]}
    if len(set(names.values())) < 2 or conflict:
        return absent, "no_clear_mixture"
    values, raw = model.arrays(keys)
    a, b = np.triu_indices(n, 1)
    protect = set(same) | {
        tuple(sorted((keys[i], keys[j])))
        for i, j in zip(a[raw[a, b] >= 24], b[raw[a, b] >= 24])
    }
    parts = atoms(keys, protect)
    labels = [{names[keys[i]] for i in comp if keys[i] in names} for comp in parts]
    if any(len(s) > 1 for s in labels):
        return absent, "pigment_contradiction"
    # Maintain average linkage exactly by weighting each original picture equally.
    m = len(parts)
    weight = np.array(list(map(len, parts)))
    alive = np.ones(m, bool)
    sim = np.full((m, m), -np.inf)
    for i, j in combinations(range(m), 2):
        sim[i, j] = sim[j, i] = values[np.ix_(sorted(parts[i]), sorted(parts[j]))].mean(
            dtype=np.float64
        )

    def partition():
        out = np.zeros(n, int)
        for k, i in enumerate(np.flatnonzero(alive)):
            out[list(parts[i])] = k
        return out

    calibrated = None
    while True:
        eligible = np.outer(alive, alive) & np.triu(np.ones((m, m), bool), 1)
        for i in np.flatnonzero(alive):
            if labels[i]:
                eligible[i, :] &= np.array([not x or x == labels[i] for x in labels])
        scores = np.where(eligible, sim, -np.inf)
        flat = int(scores.argmax())
        i, j = np.unravel_index(flat, scores.shape)
        best = scores[i, j]
        if best <= 0 and calibrated is None:
            calibrated = partition()
        if not np.isfinite(best):
            break
        other = alive.copy()
        other[[i, j]] = False
        sim[i, other] = sim[other, i] = (
            weight[i] * sim[i, other] + weight[j] * sim[j, other]
        ) / (weight[i] + weight[j])
        parts[i] |= parts[j]
        labels[i] |= labels[j]
        weight[i] += weight[j]
        alive[j] = False
    results = {"calibrated": calibrated, "two_names": partition()}
    for pred in results.values():
        assign = dict(zip(keys, pred))
        assert len({assign[i] for i in names}) >= len(set(names.values()))
        assert all(assign[i] == assign[j] for i, j in protect)
        assert all(
            assign[i] != assign[j] or names[i] == names[j]
            for i, j in combinations(names, 2)
        )
    return results, "active"


def characterize(keys, labels, base, known):
    ids = pd.Index(keys)
    a, b = np.triu_indices(len(ids), 1)
    truth = META.identity.loc[ids].to_numpy()
    seen = pd.notna(truth[a]) & pd.notna(truth[b])
    removed = labels[a] != labels[b]
    correct = seen & removed & (truth[a] != truth[b])
    hurt = seen & removed & ~correct
    out = base.astype(str).copy()
    out.loc[ids] = [f"197__{base.loc[ids[0]]}__{int(v)}" for v in labels]
    y = META.identity.loc[known]
    before = adjusted_rand_score(y, base.loc[known]) if len(y) else np.nan
    after = adjusted_rand_score(y, out.loc[known]) if len(y) else np.nan
    return {
        "pieces": len(np.unique(labels)),
        "largest": pd.Series(labels).value_counts().max(),
        "removed": removed.sum(),
        "known_removed": (seen & removed).sum(),
        "correct": correct.sum(),
        "lost": hurt.sum(),
        "base_ari": before,
        "ari": after,
        "macro": (after - before) / 4,
    }, out


def natural():
    from source import collect

    collect()
    inventory = pd.read_csv(
        DEST / "natural_inventory.csv", dtype={"group": str, "stage": str}
    ).fillna({"held_folds": ""})
    populations = sources()
    e = strict_edges()
    model = Frozen()
    records = []
    outputs = {}
    anchors = []
    for r in inventory.itertuples():
        base = populations[r.family, r.panel, r.stage]
        keys = list(map(int, r.members.split()))
        names, links, conf = certify(keys, base, e, r.mode)
        parts, reason = split(keys, names, links, conf, model)
        extra_names, extra_links, _amb = certify(
            keys, base, model.extra.assign(coarse=1.0, fine=1.0), r.mode
        )
        obs = set(links) | extra_links
        old = OUT / "149_salamander_large_dorsal" / f"{r.panel}_groups.csv"
        if reason == "active" and old.is_file():
            ref = pd.read_csv(old).set_index("image_id")
            if (
                pd.Index(keys).isin(ref.index).all()
                and ref.before.loc[keys].nunique() == 1
            ):
                pred = ref.proposed.loc[keys]
                chk = all(pred.at[i] == pred.at[j] for i, j in links) and all(
                    names[i] == names[j] or pred.at[i] != pred.at[j]
                    for i, j in combinations(names, 2)
                )
                if chk:
                    parts["archived149"] = pd.factorize(pred)[0]
        for method, labels in parts.items():
            known = base.index[META.identity.loc[base.index].notna()]
            row, out = characterize(keys, labels, base, known)
            lookup = dict(zip(keys, labels))
            cross = sum(lookup[i] != lookup[j] for i, j in obs)
            conflicts = (
                sum(
                    lookup[i] == lookup[j] and extra_names[i] != extra_names[j]
                    for i, j in combinations(extra_names, 2)
                )
                if reason == "active"
                else 0
            )
            records.append(
                dict(
                    family=r.family,
                    panel=r.panel,
                    stage=r.stage,
                    group=r.group,
                    mode=r.mode,
                    method=method,
                    reason=reason,
                    held_folds=r.held_folds,
                    anchors=r.anchors,
                    photos=len(keys),
                    known_group=r.known,
                    known_panel=len(known),
                    true_pairs=r.true_pairs,
                    positive196_broken=cross,
                    distinct196_rejoined=conflicts,
                    **row,
                )
            )
            if r.panel == "test" and r.mode == "group":
                outputs[f"{r.stage}_{method}"] = out
        if r.panel == "test" and r.mode == "group":
            for k in keys:
                anchors.append(
                    {
                        "stage": r.stage,
                        "image_id": k,
                        "anchor": names.get(k),
                        "group": r.group,
                    }
                )
    pd.DataFrame(records).to_csv(DEST / "natural_evaluation.csv", index=False)
    pd.DataFrame(anchors).to_csv(DEST / "test_members.csv", index=False)
    p = pd.DataFrame({z: populations["base", "test", z] for z in ("107", "146")})
    p.join(pd.DataFrame(outputs)).to_csv(DEST / "test_partitions.csv")
    print(
        pd.DataFrame(records)
        .query("panel=='test' and stage=='107' and mode=='group'")[
            ["method", "reason", "removed", "largest", "pieces"]
        ]
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    natural()
