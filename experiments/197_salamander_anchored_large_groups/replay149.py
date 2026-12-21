"""Reproduce the aggressive 149 partition in full image contexts and test real dominated groups."""

import numpy as np
import pandas as pd
from cuts import Frozen, split
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from source import DEST, META, OUT, certify, sources, strict_edges
from stress import evaluate_group

from experiments import salamander_large_dorsal as old


def banks(parents):
    ids, matrices = old.mixed.prepare()
    archive, raw, _ = old.prior.load()
    assert archive.index.equals(ids)
    factors, routes = old.profiles()
    ret = {}
    for name in ("new0", "new1", "holdout", "test"):
        full = parents["base", name, "107"].index
        q = full[META.orientation.loc[full].eq("top")]
        pos = ids.get_indexer(q)
        ret[name] = (q, (raw[np.ix_(pos, pos)] >= 24).copy())
    for fold, (folder, split_, cut) in factors.items():
        use = [name for name in ret if fold in routes[name]]
        if not use:
            continue
        with np.load(folder / "adapted.npz") as data:
            x = data[fold][pd.Index(data["ids"]).get_indexer(ids)]
        matrices["adapted"] = x @ x.T
        _, fit, label = old.features(split_["fit"], ids, matrices, raw)
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=500)
        ).fit(fit, label.same)
        for name in use:
            full = parents["base", name, "107"].index
            q, keep = ret[name]
            reference = set(META.identity.loc[split_["fit"].union(split_["cal"])])
            assert set(META.identity.loc[q].dropna()).isdisjoint(reference)
            ix, features, _ = old.features(full, ids, matrices, raw)
            assert ix.equals(q)
            p = model.predict_proba(features)[:, 1]
            tree = linkage(1 - p, method="average")
            labels = fcluster(tree, 1 - cut, criterion="distance")
            keep |= labels[:, None] == labels
    check = pd.read_csv(DEST / "test_partitions.csv").set_index("image_id")
    giant = pd.read_csv(DEST / "test_members.csv").query("stage==107").image_id
    q, keep = ret["test"]
    pos = q.get_indexer(giant)
    pred = connected_components(keep[np.ix_(pos, pos)], directed=False)[1]
    oldlabel = check.loc[giant, "107_archived149"].to_numpy()
    assert np.array_equal(pred[:, None] == pred, oldlabel[:, None] == oldlabel)
    return ret


def run():
    parents = sources()
    physical = strict_edges()
    views = banks(parents)
    records = []
    comparison = []
    model = Frozen()
    primary_held = set(
        META.identity.loc[
            pd.read_csv(OUT / "151_salamander_connected_recaptures/splits.csv.gz")
            .query("role in ('control','target')")
            .image_id
        ]
    )
    for panel in ("new0", "new1", "holdout"):
        q, keep = views[panel]
        rows = META.loc[q]
        groups = rows.groupby("identity").groups
        proved = physical[physical.a.isin(q) | physical.b.isin(q)]
        pool = {}
        for v in q:
            links = proved[(proved.a == v) | (proved.b == v)]
            other = [j if i == v else i for i, j in zip(links.a, links.b)]
            if any(pd.notna(META.identity[k]) for k in other):
                pool.setdefault(META.identity[v], []).append(v)
        rng = np.random.default_rng(197149)
        cases = {}
        for animal, photos in groups.items():
            if len(photos) < 5:
                continue
            for k in sorted({len(photos), max(5, len(photos) - 1)}):
                for rep in range(120 if k >= 7 else 12):
                    main = rng.choice(photos, k, replace=False)
                    minor = 12 - k if k >= 7 else 1 + rep % min(3, k - 1)
                    n = 1 + rep % minor
                    possible = [z for z in pool if z != animal]
                    if len(possible) < n:
                        continue
                    drawn = rng.choice(possible, n, replace=False)
                    extra = []
                    remaining = minor
                    for j, donor in enumerate(drawn):
                        anchor = int(rng.choice(pool[donor]))
                        free = list(set(groups[donor]) - {anchor})
                        take = (
                            remaining
                            if j == n - 1
                            else max(1, min(1 + len(free), remaining - (n - 1 - j)))
                        )
                        picks = list(
                            rng.choice(free, min(take - 1, len(free)), replace=False)
                        )
                        extra.extend([anchor] + picks)
                        remaining -= 1 + len(picks)
                    if remaining == 0:
                        cases[tuple(sorted(np.r_[main, extra]))] = (animal, k, n)
        matched = pd.read_csv(DEST / "dominant_large_real.csv.gz").drop_duplicates(
            "members"
        )
        for r in matched.itertuples():
            keys = tuple(map(int, r.members.split()))
            if set(keys) <= set(q):
                cases[keys] = (r.main, r.major, r.other_animals)
        # Also assemble explicit common held cases from the three available external donor identities,
        # so both archived models can be compared on the identical 689-frame context.
        for animal, photos in groups.items():
            if len(photos) < 7 or animal not in primary_held:
                continue
            donors = [z for z in pool if z in primary_held and z != animal]
            for k in (7, 8):
                if len(photos) < k or len(donors) < 2:
                    continue
                for rep in range(160):
                    main = rng.choice(photos, k, replace=False)
                    minor = 12 - k
                    n = min(len(donors), 2 + rep % 2)
                    chosen = rng.choice(donors, n, replace=False)
                    extra = []
                    remain = minor
                    for j, donor in enumerate(chosen):
                        anchor = int(rng.choice(pool[donor]))
                        free = list(set(groups[donor]) - {anchor})
                        take = (
                            remain
                            if j == n - 1
                            else max(1, min(1 + len(free), remain - (n - 1 - j)))
                        )
                        picks = list(
                            rng.choice(free, min(take - 1, len(free)), replace=False)
                        )
                        extra.extend([anchor] + picks)
                        remain -= 1 + len(picks)
                    if remain == 0:
                        cases[tuple(sorted(np.r_[main, extra]))] = (animal, k, n)
        for case, (keys, (animal, major, n)) in enumerate(cases.items()):
            ix = q.get_indexer(keys)
            subset = pd.Series("g", index=pd.Index(keys))
            names, links, conf = certify(keys, subset, physical, "group")
            adj = keep[np.ix_(ix, ix)].copy()
            idx = {i: j for j, i in enumerate(keys)}
            for i, j in links:
                adj[idx[i], idx[j]] = adj[idx[j], idx[i]] = True
            labels = connected_components(adj, directed=False)[1]
            inconsistent = any(
                len({names[i] for i in keys if i in names and labels[idx[i]] == g}) > 1
                for g in np.unique(labels)
            )
            active = len(set(names.values())) >= 2 and not conf and not inconsistent
            pred = labels if active else np.zeros(len(keys), int)
            other_held = set(META.identity.loc[list(keys)]).issubset(primary_held)
            sp, reason = (
                split(keys, names, links, conf, model)
                if other_held
                else ({}, "other_fit")
            )
            for stage in ("107", "146"):
                base = parents["base", panel, stage].copy()
                base.loc[list(keys)] = "anchored197_case"
                report = evaluate_group(keys, pred, base, META)
                records.append(
                    dict(
                        panel=panel,
                        stage=stage,
                        case=case,
                        members=" ".join(map(str, keys)),
                        photos=len(keys),
                        major=major,
                        main=animal,
                        minorities=n,
                        known_names=len(set(names.values())),
                        inconsistent=inconsistent,
                        active=active,
                        eligible=len(keys) >= 12,
                        **report,
                    )
                )
                if other_held:
                    r = evaluate_group(keys, sp["calibrated"], base, META)
                    comparison.append(
                        {
                            "panel": panel,
                            "stage": stage,
                            "case": case,
                            "photos": len(keys),
                            "major": major,
                            "main": animal,
                            "reason158": reason,
                            "active149": active,
                            "macro149": report["macro"],
                            "macro158": r["macro"],
                            "lost149": report["lost"],
                            "lost158": r["lost"],
                            "removed149": report["removed"],
                            "removed158": r["removed"],
                        }
                    )
    pd.DataFrame(records).to_csv(DEST / "dominant_149.csv.gz", index=False)
    pd.DataFrame(comparison).to_csv(
        DEST / "dominant_149_158_same_cases.csv", index=False
    )
    print("full 149 reproduction; dominated case evaluations", len(records), flush=True)


if __name__ == "__main__":
    run()
