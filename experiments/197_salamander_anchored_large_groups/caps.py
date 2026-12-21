"""Conservative full-ARI bounds when several true animals can each reach the same cap."""

import pandas as pd
from cuts import Frozen, atoms
from sensitivity import ari, choose2, counts, environments, group_statistics
from source import DEST, META, certify, sources, strict_edges


def run():
    p = pd.read_csv(DEST / "test_partitions.csv").set_index("image_id")
    rows = pd.read_csv(DEST / "test_members.csv").query("stage==107")
    keys = rows.image_id
    g = len(keys)
    pops = sources()
    m = Frozen()
    base = pops["base", "test", "107"]
    _, links, _ = certify(keys, base, strict_edges(), "group")
    _, extra, _ = certify(keys, base, m.extra.assign(coarse=1.0, fine=1.0), "group")
    must = atoms(keys, links | extra)
    saved = sum(choose2(len(unit)) for unit in must)
    out = []
    for stage in ["107", "146"]:
        outside = pops["base", "test", stage].drop(keys)
        actual = int(counts(outside.to_numpy()))
        env = environments(keys, pops, stage, 197700)
        for name, yt, z in env:
            G, P, I = map(int, group_statistics(yt, z))
            prec = I / P
            for source, pc, tp in [
                ("measured_panel", P, I),
                (
                    "test_pair_count_with_transferred_precision",
                    actual,
                    round(actual * prec),
                ),
            ]:
                for cap in [2, 4, 6, 7, 8, 12, 20, 30, 40, 51]:
                    ceiling = g // cap * choose2(cap) + choose2(g % cap)
                    for method in ["calibrated", "two_names", "archived149"]:
                        labels = p.loc[keys, f"{stage}_{method}"].to_numpy()
                        D = choose2(g) - counts(labels)
                        remainder = choose2(g) - D
                        for cross in [0, 52, 156, 364]:
                            # For a fixed number of true pairs, least gain occurs at largest feasible losses.
                            # Retained includes at least the physical must-link. The bounds on all other pairs
                            # deliberately relax transitivity and both negative anchors, hence remain conservative.
                            worst = 1.0
                            best = -1.0
                            worstcount = None
                            worstloss = None
                            for actual_true in range(saved, ceiling + 1):
                                total = int(G + actual_true + cross)
                                before = ari(
                                    689, total, pc + choose2(g), tp + actual_true
                                )
                                loss_hi = min(int(D), actual_true - saved)
                                loss_lo = max(0, actual_true - remainder)
                                low = (
                                    ari(
                                        689,
                                        total,
                                        pc + choose2(g) - D,
                                        tp + actual_true - loss_hi,
                                    )
                                    - before
                                ) / 4
                                high = (
                                    ari(
                                        689,
                                        total,
                                        pc + choose2(g) - D,
                                        tp + actual_true - loss_lo,
                                    )
                                    - before
                                ) / 4
                                if low < worst:
                                    worst = low
                                    worstcount = actual_true
                                    worstloss = loss_hi
                                best = max(best, high)
                            out.append(
                                {
                                    "stage": stage,
                                    "method": method,
                                    "source": source,
                                    "background": name,
                                    "cap": cap,
                                    "maximum_true": ceiling,
                                    "known_positive": saved,
                                    "cross_true": cross,
                                    "outside_predicted": pc,
                                    "outside_true": G,
                                    "outside_joint": tp,
                                    "lower": worst,
                                    "upper": best,
                                    "worst_true": worstcount,
                                    "worst_lost": worstloss,
                                }
                            )
    pd.DataFrame(out).to_csv(DEST / "multiple_dominant_bounds.csv", index=False)
    t = META[META.dataset.eq("SalamanderID2025") & META.orientation.eq("top")].copy()
    t["year"] = pd.to_datetime(t.date).dt.year
    years = (
        t.groupby(["split", "year"], dropna=False).size().rename("photos").reset_index()
    )
    years.to_csv(DEST / "years.csv", index=False)
    known = (
        t[t.identity.notna()]
        .groupby("identity")
        .agg(photos=("orientation", "size"), dates=("date", "nunique"))
    )
    known.to_csv(DEST / "observed_recaptures.csv")
    pd.DataFrame({"date": META.date.loc[keys].to_numpy()}).value_counts().rename(
        "photos"
    ).to_csv(DEST / "test_dates.csv")
    print("maximum photos/dates", known.max().to_dict(), flush=True)


if __name__ == "__main__":
    run()
