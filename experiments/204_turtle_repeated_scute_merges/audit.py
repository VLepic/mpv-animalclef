"""Measure failures of sparse evidence and transport to separately discovered season groups."""

import json

import numpy as np
import pandas as pd
from geometry import DEST, old
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from study import BASES, analyze_groups, quantify

from experiments import visual_recaptures_eval as recapture
from experiments.lora_evaluate import cluster


def population_counts(base, meta, active_heads):
    y = meta.identity.loc[base.index]
    known = y.notna()
    a, b = np.triu_indices(len(y), 1)
    ka = known.to_numpy()
    truth = y.to_numpy()
    g = base.to_numpy()
    same = ka[a] & ka[b] & (truth[a] == truth[b]) & (g[a] != g[b])
    valid = base.index.isin(active_heads)
    return int(same.sum()), int((same & valid[a] & valid[b]).sum())


def safe_scenarios(options):
    eligible = options[options.photo_matching >= 2] if len(options) else options
    return (
        {
            "potential_group_merges": len(options),
            "repeated_photo": len(eligible),
            "repeated_days": int(
                ((eligible.date_matching >= 2) & (eligible.cross_day > 0)).sum()
            ),
            "rivals": int(eligible.rival.sum()),
            "identity_veto": int((eligible.ambiguous | eligible.distinct_names).sum()),
        }
        if len(options)
        else {
            "potential_group_merges": 0,
            "repeated_photo": 0,
            "repeated_days": 0,
            "rivals": 0,
            "identity_veto": 0,
        }
    )


def independently_cluster(photos, dates, vec, cut):
    days = sorted(set(dates))
    latter = dates.isin(days[len(days) // 2 :]).to_numpy()
    labels = pd.Series(index=photos, dtype=object)
    for i, mask in enumerate([~latter, latter]):
        here = photos[mask]
        local = vec.loc[here].to_numpy()
        labels.loc[here] = [f"{i}/{n}" for n in cluster(local @ local.T, cut)]
    return labels.astype(str)


def main():
    meta, parents, _ = old.parents_and_rows()
    witnesses = pd.read_csv(DEST / "witnesses.csv.gz")
    with np.load(DEST / "geometry.npz") as f:
        heads = f["photo_ids"]
    strict = pd.read_csv(
        old.DEST.parent / "194_visual_recaptures/turtle_matches.csv"
    ).query("strict")
    folder = old.DEST.parent / "60_species_lora/turtle"
    direct = json.loads((folder / "thresholds.json").read_text())["adapted"]["direct"]
    assert direct["weight"] == 0
    with np.load(folder / "vectors.npz") as bank:
        vectors = pd.DataFrame(
            normalize(bank["adapted"].astype(np.float32)), index=bank["image_id"]
        )
    stages, option_tables, session_results, session_groups, view_rows = (
        [],
        [],
        [],
        [],
        [],
    )
    for panel, source in parents.items():
        local = witnesses[witnesses.panel.eq(panel)].copy()
        _, clean, ambiguous, _, _ = recapture.evidence(source, strict)
        y = meta.identity.loc[source.index]
        for c, name in BASES.items():
            base = source[c].astype(str)
            possible, measured = population_counts(base, meta, heads)
            for gate, keep in [
                ("geometry", np.ones(len(local), bool)),
                ("same_side", local.predicted_view.eq("same")),
                ("body", local.body),
                ("witness", local.witness),
            ]:
                edges = local.assign(witness=keep)
                opts = analyze_groups(base, edges, clean, ambiguous, meta)
                foreign = base.loc[edges.a].to_numpy() != base.loc[edges.b].to_numpy()
                cross = edges[foreign & edges.witness]
                stages.append(
                    {
                        "panel": panel,
                        "base": name,
                        "gate": gate,
                        "possible_true": possible,
                        "visible_true": measured,
                        "external_edges": len(cross),
                        "known": int(cross.known.sum()),
                        "true": int(cross.correct.sum()),
                        **safe_scenarios(opts),
                    }
                )
                if len(opts):
                    labelled = y.dropna()
                    delta = []
                    if len(labelled):
                        before = adjusted_rand_score(labelled, base.loc[labelled.index])
                        for r in opts.itertuples():
                            joined = base.mask(base.eq(r.y), r.x).loc[labelled.index]
                            delta.append(adjusted_rand_score(labelled, joined) - before)
                    opts["single_merge_delta"] = delta if len(labelled) else np.nan
                    option_tables.append(opts.assign(panel=panel, base=name, gate=gate))
                if gate in ("geometry", "witness"):
                    detail = cross.copy()
                    detail["group_x"] = base.loc[detail.a].to_numpy()
                    detail["group_y"] = base.loc[detail.b].to_numpy()
                    view_rows.append(detail.assign(base=name, gate=gate))
        base = independently_cluster(
            source.index, meta.date.loc[source.index], vectors, direct["cut"]
        )
        opts = analyze_groups(base, local, clean, ambiguous, meta)
        if len(opts):
            opts["separate_periods"] = [
                s[0] != t[0] for s, t in zip(opts.x, opts.y, strict=True)
            ]
            session_groups.append(opts.assign(panel=panel))
        for rule in ["days", "photos"]:
            for measure in ["all", "between_periods"]:
                localized = opts
                if measure == "between_periods" and len(opts):
                    localized = opts[opts.separate_periods]
                _, stats = quantify(base, y, localized, rule)
                session_results.append(
                    {
                        "panel": panel,
                        "groups": base.nunique(),
                        "photos": len(base),
                        "known": int(y.notna().sum()),
                        "rule": rule,
                        "measure": measure,
                        **stats,
                    }
                )
    pd.DataFrame(stages).to_csv(DEST / "ablation.csv", index=False)
    pd.concat(option_tables, ignore_index=True).to_csv(
        DEST / "ablation_group_options.csv.gz", index=False
    )
    pd.concat(view_rows, ignore_index=True).to_csv(
        DEST / "external_scutes.csv.gz", index=False
    )
    pd.DataFrame(session_results).to_csv(DEST / "independent_periods.csv", index=False)
    pd.concat(session_groups, ignore_index=True).to_csv(
        DEST / "independent_period_groups.csv.gz", index=False
    )


if __name__ == "__main__":
    main()
