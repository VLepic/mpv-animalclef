"""Large end-to-end mixtures: true dominant training photos plus named minority donors."""

import numpy as np
import pandas as pd
from cuts import Frozen, split
from source import DEST, META, certify, designs, sources, strict_edges
from stress import evaluate_group


def run():
    m = Frozen()
    edges = strict_edges()
    parents = sources()
    _, control, target = designs()
    held = set(META.identity.loc[np.r_[control, target]])
    t = META.loc[m.ids]
    train = t[t.identity.isin(held)]
    by = train.groupby("identity").groups
    external = edges[edges.a.isin(train.index) & edges.b.isin(train.index)]
    donors = np.union1d(external.a, external.b)
    animals = META.identity.loc[donors].groupby(META.identity.loc[donors]).groups
    rng = np.random.default_rng(19797)
    records = []
    base = parents["base", "new0", "107"]
    also = parents["base", "new1", "107"]
    uniform = parents["density150", "uniform_3", "HDBSCAN"]
    groups = {}
    for name, g in by.items():
        if len(g) < 7:
            continue
        for major in [7, 8]:
            if len(g) < major:
                continue
            for rep in range(160):
                k = 12 - major
                core = list(rng.choice(g, major, replace=False))
                available = [a for a in animals if a != name]
                # Spread minority across 1..K real individuals. Always leave a reference when possible.
                n = 1 + rep % k
                chosen = rng.choice(available, n, replace=False)
                minor = []
                left = k
                for j, animal in enumerate(chosen):
                    anchor = rng.choice(animals[animal])
                    reference = next(i for i in animals[animal] if i != anchor)
                    extra = [z for z in by[animal] if z not in (anchor, reference)]
                    take = (
                        left
                        if j == n - 1
                        else max(1, min(1 + len(extra), left - (n - 1 - j)))
                    )
                    picks = list(
                        rng.choice(extra, min(take - 1, len(extra)), replace=False)
                    )
                    minor.extend([anchor] + picks)
                    left -= 1 + len(picks)
                if left == 0:
                    groups[tuple(sorted(core + minor))] = (major, n, name)
    for rep, (keys, (major, n, name)) in enumerate(groups.items()):
        ids = pd.Index(keys)
        base_group = pd.Series("g", index=ids)
        names, same, conf = certify(ids, base_group, edges, "group")
        parts, reason = split(keys, names, same, conf, m)
        known = set(names.values())
        for bg, se in [("new0", base), ("new1", also), ("uniform3", uniform)]:
            outside = se.index.difference(keys)
            take = np.random.default_rng(1979700 + rep).choice(
                outside, 689 - len(ids), replace=False
            )
            full = pd.concat([se.loc[take].astype(str), base_group])
            for method, lab in parts.items():
                records.append(
                    dict(
                        case=rep,
                        members=" ".join(map(str, keys)),
                        main=name,
                        major=major,
                        other_animals=n,
                        background=bg,
                        known_names=len(known),
                        reason=reason,
                        method=method,
                        **evaluate_group(keys, lab, full, META),
                    )
                )
    pd.DataFrame(records).to_csv(DEST / "dominant_large_real.csv.gz", index=False)
    print(len(groups), "distinct actual-photo mixtures", flush=True)


if __name__ == "__main__":
    run()
