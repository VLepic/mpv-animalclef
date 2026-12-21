"""Outcomes by capture orientation and existing cluster membership, without refitting."""

import numpy as np
import pandas as pd
from registered import DEST, parents_and_rows

from experiments.turtle_cross_side_heads import SIDES


def run():
    meta, parents, _ = parents_and_rows()
    records = []
    held = []
    for variant, prefix in [("primary", ""), ("wider", "wider_")]:
        data = pd.read_csv(DEST / f"{prefix}retrieved.csv.gz").merge(
            pd.read_csv(DEST / f"{prefix}geometry.csv.gz"),
            on=["a", "b"],
            validate="many_to_one",
        )
        if variant == "wider":
            data = data[data.panel.isin(["fit", "cal"])]
        for panel, pairs in data.groupby("panel"):
            y1 = meta.identity.loc[pairs.a].to_numpy()
            y2 = meta.identity.loc[pairs.b].to_numpy()
            known = pd.notna(y1) & pd.notna(y2)
            same = known & (y1 == y2)
            orient1 = meta.orientation.loc[pairs.a].map(SIDES).to_numpy()
            orient2 = meta.orientation.loc[pairs.b].map(SIDES).to_numpy()
            lateral = np.isin(orient1, ["left", "right"]) & np.isin(
                orient2, ["left", "right"]
            )
            same_side = lateral & (orient1 == orient2)
            member = np.full(len(pairs), "unpartitioned", dtype=object)
            if panel != "fit":
                parent = parents[panel]["before"]
                together = (
                    parent.loc[pairs.a].to_numpy() == parent.loc[pairs.b].to_numpy()
                )
                member = np.where(together, "within75", "across75")
            reg = pairs.anchors.to_numpy() >= 4
            sc = reg & (pairs.scutes.to_numpy() >= 2) & (pairs.advantage.to_numpy() > 0)
            if variant == "primary" and panel in (
                "2019_20",
                "2021_22",
                "sparse",
                "bouts",
                "full",
                "animals_a",
                "animals_b",
            ):
                rows = pairs.loc[
                    sc, ["a", "b", "anchors", "scutes", "wrong_shift"]
                ].copy()
                rows["panel"] = panel
                rows["identity_a"], rows["identity_b"] = y1[sc], y2[sc]
                rows["correct"] = same[sc]
                groups = parents[panel]["before"]
                sizes = groups.value_counts()
                one, two = groups.loc[rows.a].to_numpy(), groups.loc[rows.b].to_numpy()
                rows["same_75"] = one == two
                rows["size_a_75"], rows["size_b_75"] = (
                    sizes.loc[one].to_numpy(),
                    sizes.loc[two].to_numpy(),
                )
                held.append(rows)
            for group in ["any", *np.unique(member)]:
                incl = np.ones(len(pairs), bool) if group == "any" else member == group
                for category, view in [
                    ("all", np.ones(len(pairs), bool)),
                    ("same_lateral", same_side),
                    ("opposite_lateral", lateral & ~same_side),
                    ("other", ~lateral),
                ]:
                    for tier, accept in [
                        ("retrieval", incl & view),
                        ("registration", incl & view & reg),
                        ("scutes", incl & view & sc),
                    ]:
                        records.append(
                            {
                                "variant": variant,
                                "panel": panel,
                                "group": group,
                                "orientation": category,
                                "tier": tier,
                                "pairs": accept.sum(),
                                "known": (known & accept).sum(),
                                "correct": (same & accept).sum(),
                                "animals": len(set(y1[same & accept])),
                            }
                        )
    pd.concat(held, ignore_index=True).to_csv(
        DEST / "held_scute_pairs.csv", index=False
    )
    pd.DataFrame(records).to_csv(DEST / "pair_audit.csv", index=False)


if __name__ == "__main__":
    run()
