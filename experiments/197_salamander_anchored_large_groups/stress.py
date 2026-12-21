"""Natural gold-anchor counterfactuals and real-photo, dominant-animal contamination tests."""

import numpy as np
import pandas as pd
from cuts import Frozen, split
from sklearn.metrics import adjusted_rand_score
from source import DEST, META, certify, designs, sources, strict_edges


def evaluate_group(keys, labels, parent, meta):
    g = np.asarray(keys)
    q = pd.Index(parent.index)
    i = q.get_indexer(g)
    assert i.min() >= 0
    truth = meta.identity.loc[q].astype(str)
    before = pd.factorize(parent)[0]
    after = before.copy()
    after[i] = before.max() + 1 + labels
    ari = adjusted_rand_score(truth, before)
    result = adjusted_rand_score(truth, after)
    a, b = np.triu_indices(len(keys), 1)
    removed = labels[a] != labels[b]
    t = truth.to_numpy()[i]
    loss = int((removed & (t[a] == t[b])).sum())
    return {
        "removed": int(removed.sum()),
        "lost": loss,
        "correct": int(removed.sum()) - loss,
        "base_ari": ari,
        "ari": result,
        "macro": (result - ari) / 4,
    }


def natural_oracle(m, edges, parents):
    table = pd.read_csv(
        DEST / "natural_inventory.csv", dtype={"group": str, "stage": str}
    ).query("mode=='group' and known==photos and known_animals>=2 and fit_overlap==0")
    out = []
    rng = np.random.default_rng(19771)
    for r in table.itertuples():
        base = parents[r.family, r.panel, r.stage]
        keys = np.array(list(map(int, r.members.split())))
        y = META.identity.loc[keys].to_numpy()
        names, links, conf = certify(keys, base, edges, "group")
        a, b = np.triu_indices(len(keys), 1)
        possible = np.flatnonzero(y[a] != y[b])
        chosen = rng.choice(possible, min(12, len(possible)), replace=False)
        for rep, k in enumerate(chosen):
            anchors = names | {keys[a[k]]: y[a[k]], keys[b[k]]: y[b[k]]}
            parts, reason = split(keys, anchors, links, conf, m)
            if not META.identity.loc[base.index].notna().all():
                continue
            for method, labels in parts.items():
                out.append(
                    dict(
                        family=r.family,
                        panel=r.panel,
                        stage=r.stage,
                        group=r.group,
                        members=r.members,
                        rep=rep,
                        photos=len(keys),
                        true_pairs=r.true_pairs,
                        animals=r.known_animals,
                        method=method,
                        reason=reason,
                        **evaluate_group(keys, labels, base, META),
                    )
                )
    pd.DataFrame(out).to_csv(DEST / "natural_oracle.csv.gz", index=False)


def actual_stress(m, edges, parents):
    _design, control, target = designs()
    held = set(META.identity.loc[np.r_[control, target]])
    known = META.loc[m.ids]
    known = known[known.identity.isin(held)]
    top = known.index
    by = known.groupby("identity").groups
    rng = np.random.default_rng(19773)
    external = edges[edges.a.isin(top) & edges.b.isin(top)]
    ek = np.union1d(external.a, external.b)
    center = np.median(m.scores, axis=0)
    m.ids.get_indexer(ek)
    examples = {}
    base_full = parents["base", "new0", "107"]
    base2 = parents["base", "new1", "107"]
    base3 = parents["density150", "uniform_3", "HDBSCAN"]
    background = [("new0", base_full), ("new1", base2), ("uniform3", base3)]
    for animal, g in by.items():
        if len(g) < 3:
            continue
        g = np.asarray(g)
        candidates = [i for i in ek if META.identity[i] != animal]
        sim = center[np.ix_(m.ids.get_indexer(g), m.ids.get_indexer(candidates))].max(
            axis=0
        )
        rank = [candidates[i] for i in np.argsort(-sim)]
        don = []
        used = set()
        for i in rank:
            if META.identity[i] not in used:
                don.append(i)
                used.add(META.identity[i])
        for keep in sorted({len(g), max(3, len(g) - 1)}):
            major = list(g[:keep])
            for k in sorted({1, 2, 4, 12 - keep}):
                if k <= 0 or k >= keep:
                    continue
                for layout in ["one_other", "different_others"]:
                    choices = don[:3]
                    for d in choices:
                        if layout == "different_others":
                            other = [d] + [z for z in don if z != d][: k - 1]
                        else:
                            chosen_id = META.identity[d]
                            possible = np.asarray([v for v in by[chosen_id] if v != d])
                            other = [d, *rng.permutation(possible)[: k - 1]]
                        if len(other) != k:
                            continue
                        keys = tuple(sorted(major + other))
                        examples.setdefault(keys, (animal, keep, k, layout))
    out = []
    for num, (keys, (animal, major, k, layout)) in enumerate(examples.items()):
        ids = pd.Index(keys)
        base = pd.Series("g", index=ids)
        names, links, conf = certify(ids, base, edges, "group")
        truth = META.identity.loc[ids]
        x = next(i for i in ids if truth[i] == animal)
        y = next(i for i in ids if truth[i] != animal)
        n_real = len(set(names.values()))
        # The oracle supplements known names only for the diagnostic conditional experiment.
        for typ, anchors in [
            ("found", names),
            ("oracle", names | {x: truth[x], y: truth[y]}),
        ]:
            parts, reason = split(keys, anchors, links, conf, m)
            for bg, parent in background:
                outside = parent.index.difference(ids)
                take = np.random.default_rng(19773000 + num).choice(
                    outside, 689 - len(ids), replace=False
                )
                full = pd.concat([parent.loc[take].astype(str), base])
                assert len(full.index.unique()) == 689
                for method, labels in parts.items():
                    out.append(
                        dict(
                            case=num,
                            background=bg,
                            mode=typ,
                            real_names=n_real,
                            reason=reason,
                            method=method,
                            layout=layout,
                            members=" ".join(map(str, keys)),
                            photos=len(keys),
                            major=major,
                            others=k,
                            main=animal,
                            different_days=META.date.loc[
                                ids[truth == animal]
                            ].nunique(),
                            eligible=len(keys) >= 12,
                            **evaluate_group(keys, labels, full, META),
                        )
                    )
    pd.DataFrame(out).to_csv(DEST / "dominant_real.csv.gz", index=False)
    print("actual stress cases", len(examples), flush=True)


if __name__ == "__main__":
    parents = sources()
    e = strict_edges()
    m = Frozen()
    natural_oracle(m, e, parents)
    actual_stress(m, e, parents)
