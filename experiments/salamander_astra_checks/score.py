"""Score the original holdout proposals and both locked visual reviews."""

import numpy as np
import pandas as pd

from experiments.lynx_patch_matching.run import merge
from experiments.salamander_astra_checks.prepare import OUT
from experiments.salamander_gland.local import OUT as GLAND
from experiments.salamander_unordered.run import count_pairs


def main(output=OUT):
    p = pd.read_csv(output / "proposals.csv")
    hold = pd.read_csv(GLAND / "clusters.csv")
    answers = pd.read_csv(output / "answers.csv")
    assert not answers.duplicated(["mode", "case"]).any()
    extras = p.extra_a.notna() | p.extra_b.notna()
    for mode, cases in [("pair", p.case), ("context", p.loc[extras, "case"])]:
        part = answers[answers["mode"] == mode]
        assert set(part.case) == set(cases)
        p = p.merge(
            part[["case", "decision"]].rename(columns={"decision": mode}),
            on="case",
            how="left",
            validate="one_to_one",
        )
    y = hold.identity.to_numpy()
    labels = hold.base.to_numpy()
    before = count_pairs(y, labels)
    truth = hold.set_index("image_id").identity
    p["impure_visible"] = p.apply(
        lambda r: (
            len(
                {
                    truth.loc[int(r[k])]
                    for k in ["top", "right", "extra_a", "extra_b"]
                    if pd.notna(r[k])
                }
            )
            > 1
        ),
        axis=1,
    )
    p["pair_yes"] = p.pair.eq("CONFIRM")
    p["passes_context"] = ~p.context.eq("VETO")
    p["cascade_yes"] = p.pair_yes & p.passes_context
    p.to_csv(output / "graded.csv", index=False)
    out = []
    for n in (3, 5) if output.name == "updated" else (5, 30):
        pool = p[p["rank"] <= n]
        for mode, allowed in [
            ("base", np.zeros(len(pool), bool)),
            ("local", np.ones(len(pool), bool)),
            ("astra_pair", pool.pair_yes),
            ("exploratory_clear_reject_only", ~pool.pair.eq("REJECT")),
            ("extra_veto_only", pool.passes_context),
            ("astra_pair_and_extra_veto", pool.cascade_yes),
        ]:
            selected = pool[allowed]
            new = merge(labels, selected, "score", -np.inf)
            counts = count_pairs(y, new)
            out.append(
                {
                    "top_n": n,
                    "method": mode,
                    "proposals": len(selected),
                    "direct_correct": int(selected.same.sum()),
                    "direct_wrong": int((~selected.same).sum()),
                    "empty_accepted": int(selected["empty"].sum()),
                    "actual_merges": before["groups"] - counts["groups"],
                    "new_TP": counts["tp"] - before["tp"],
                    "new_FP": counts["fp"] - before["fp"],
                    "ARI": counts["ari"],
                }
            )
    s = pd.DataFrame(out)
    s.to_csv(output / "results.csv", index=False)
    print(s.to_string(index=False))
    print(pd.crosstab(p.pair, p.same))
    print(pd.crosstab(p.context, p.impure_visible))


if __name__ == "__main__":
    import sys

    main(OUT / "updated" if "--updated" in sys.argv else OUT)
