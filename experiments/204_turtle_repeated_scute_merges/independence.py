"""Measure label overlap with both legacy adapters and score genuinely unseen animals."""

import numpy as np
import pandas as pd
from audit import independently_cluster
from geometry import DEST, old
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from study import BASES, fragment


def report(base, truth, opts, never):
    pred = base.copy()
    for r in opts.itertuples():
        pred.loc[base == r.y] = r.x
    names = truth[truth.isin(never)]
    if not len(names):
        return {"known": 0, "true_new": 0, "false_new": 0, "delta": None}
    a, b = np.triu_indices(len(names), 1)
    original = base.loc[names.index].to_numpy()
    new = pred.loc[names.index].to_numpy()
    added = (original[a] != original[b]) & (new[a] == new[b])
    t = names.to_numpy()
    return {
        "known": len(names),
        "true_new": int((added & (t[a] == t[b])).sum()),
        "false_new": int((added & (t[a] != t[b])).sum()),
        "delta": adjusted_rand_score(t, new) - adjusted_rand_score(t, original),
    }


def run():
    meta, parents, panels = old.parents_and_rows()
    body = pd.read_csv(old.DEST.parent / "60_species_lora/turtle/split.csv").set_index(
        "image_id"
    )
    gallery = set(meta.identity.loc[body[body.used_for_fit].index].dropna())
    selection = set(meta.identity.loc[body[body.used_for_selection].index].dropna())
    role = pd.read_csv(
        old.DEST.parent / "123_turtle_historical_head_lora/photo_roles.csv"
    )
    head_names = set(role[role.role.isin(["gallery", "epoch"])].identity)
    fit = set(meta.identity.loc[panels["fit"]])
    cal = set(meta.identity.loc[panels["cal"]])
    original = pd.read_csv(DEST / "group_options.csv.gz", dtype={"x": str, "y": str})
    alt = pd.read_csv(DEST / "independent_period_groups.csv.gz")
    with np.load(old.DEST.parent / "60_species_lora/turtle/vectors.npz") as f:
        vec = pd.DataFrame(
            normalize(f["adapted"].astype(np.float32)), index=f["image_id"]
        )
    overlaps, effects = [], []
    for name, p in parents.items():
        truth = meta.identity.loc[p.index]
        names = set(truth.dropna())
        never = names - (fit | cal | head_names | gallery | selection)
        overlaps.append(
            {
                "panel": name,
                "known_photos": int(truth.notna().sum()),
                "known_names": len(names),
                "body_fit_names": len(names & gallery),
                "body_selection_names": len(names & selection),
                "body_fit_photos": int(
                    p.index.isin(body[body.used_for_fit].index).sum()
                ),
                "body_selection_photos": int(
                    p.index.isin(body[body.used_for_selection].index).sum()
                ),
                "head_fit_or_selection_names": len(names & head_names),
                "pair_fit_names": len(names & fit),
                "pair_cal_names": len(names & cal),
                "never_names": len(never),
                "never_photos": int(truth.isin(never).sum()),
            }
        )
        for column, base in BASES.items():
            for context in ["original", "chronological", "interleaved"]:
                labels = fragment(p[column], meta.date, context)
                opts = original[
                    original.panel.eq(name)
                    & original.base.eq(int(base))
                    & original.context.eq(context)
                ]
                for rule in ["days", "photos"]:
                    effects.append(
                        {
                            "panel": name,
                            "base": base,
                            "context": context,
                            "rule": rule,
                            **report(labels, truth, opts[opts[rule]], never),
                        }
                    )
        labels = independently_cluster(p.index, meta.date.loc[p.index], vec, 0.445)
        opts = alt[alt.panel.eq(name)]
        for rule in ["days", "photos"]:
            effects.append(
                {
                    "panel": name,
                    "base": "60",
                    "context": "independent_periods",
                    "rule": rule,
                    **report(labels, truth, opts[opts[rule]], never),
                }
            )
    pd.DataFrame(overlaps).to_csv(DEST / "identity_overlap.csv", index=False)
    pd.DataFrame(effects).to_csv(DEST / "never_seen_evaluation.csv", index=False)


if __name__ == "__main__":
    run()
