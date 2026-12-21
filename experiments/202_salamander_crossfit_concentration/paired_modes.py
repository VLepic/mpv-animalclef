"""Combine two views inside each held-out rotation and audit the physical target features."""

import numpy as np
import pandas as pd
from study import BOTH, DEST, PIG, challenge_group, solver, triplets


def run():
    g = pd.read_csv(DEST / "identity_folds.csv").set_index("identity")
    lim = pd.read_csv(DEST / "limits.csv", dtype={"rotation": str})
    group, anchors = challenge_group()
    rows = []
    person = []
    out_mats = {}
    for rotation in range(3):
        held = g.index[g.part == (rotation + 2) % 3]
        raw = {}
        for name in [PIG, BOTH]:
            with np.load(DEST / f"held_{rotation}_{name}.npz") as saved:
                current = pd.Index(saved["ids"])
                raw[name] = saved["scores"]
            if name == PIG:
                ids = current
            else:
                assert ids.equals(current)
        dst = ids.get_indexer(group)
        assert dst.min() >= 0
        for scope in ["all", "distinct_days"]:
            cutoff = {
                name: lim[
                    (lim.rotation == str(rotation))
                    & (lim["view"] == name)
                    & (lim.scope == scope)
                ].threshold.iloc[0]
                for name in [PIG, BOTH]
            }
            margins = np.stack([raw[name] - cutoff[name] for name in [PIG, BOTH]])
            for method, mat in [
                ("agreement_both_views", margins.min(axis=0)),
                ("support_either_view", margins.max(axis=0)),
            ]:
                target = mat[np.ix_(dst, dst)]
                out_mats[rotation, method, scope] = target
                part = pd.DataFrame(triplets(mat, ids, held, rotation, method, "held"))
                part = part if scope == "all" else part[part.different_days]
                bad = part.value < 0
                rows.append(
                    {
                        "rotation": str(rotation),
                        "method": method,
                        "scope": scope,
                        "held": part.identity.nunique(),
                        "bad_animals": part.loc[bad, "identity"].nunique(),
                        "triplets": len(part),
                        "bad_triplets": bad.sum(),
                    }
                    | solver(target, 0.0, scope, group, anchors)
                )
                for name, v in part.groupby("identity"):
                    person.append(
                        {
                            "rotation": rotation,
                            "method": method,
                            "scope": scope,
                            "identity": name,
                            "weakest": v.value.min(),
                            "bad": int((v.value < 0).sum()),
                        }
                    )
    for method in ["agreement_both_views", "support_either_view"]:
        for scope in ["all", "distinct_days"]:
            combine = np.stack([out_mats[i, method, scope] for i in range(3)])
            rows.append(
                {"rotation": "any_rotation", "method": method, "scope": scope}
                | solver(combine.max(axis=0), 0.0, scope, group, anchors)
            )
    pd.DataFrame(rows).to_csv(DEST / "paired_limits.csv", index=False)
    pd.DataFrame(person).to_csv(DEST / "paired_held.csv", index=False)
    observed = pd.read_csv(DEST / "triplets.csv.gz")
    replayed = []
    for (name, scope), v in lim[lim.rotation.isin(["0", "1", "2"])].groupby(
        ["view", "scope"]
    ):
        for r in v.itertuples():
            z = observed[
                (observed.rotation == int(r.rotation)) & (observed["view"] == name)
            ]
            z = z if scope == "all" else z[z.different_days]
            cal = z[z.role == "cal"]
            held = z[z.role == "held"]
            w = cal.sort_values("value").iloc[0]
            u = held.sort_values("value").iloc[0]
            replayed.append(
                {
                    "rotation": r.rotation,
                    "view": name,
                    "scope": scope,
                    "cal_identity": w.identity,
                    "cal_weakest": w.value,
                    "cal_triplet": f"{w.a} {w.b} {w.c}",
                    "held_identity": u.identity,
                    "held_weakest": u.value,
                    "held_triplet": f"{u.a} {u.b} {u.c}",
                }
            )
    pd.DataFrame(replayed).to_csv(DEST / "threshold_witnesses.csv", index=False)


if __name__ == "__main__":
    run()
