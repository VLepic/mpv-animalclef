"""Frozen classifications, populations and physical constraints for the large-group study."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments import visual_recaptures_eval as physical
from experiments.graphs import META, OUT
from experiments.salamander_connected_training import designs

DEST = Path(__file__).resolve().parent
STRESS = OUT / "150_salamander_density_stress"
PHYS = OUT / "195_salamander_physical_anchor_splits"
F194 = OUT / "194_visual_recaptures"
F196 = OUT / "196_salamander_capture_alignment"
F158 = OUT / "158_salamander_bilateral_pores"


def strict_edges():
    return pd.read_csv(F194 / "salamander_matches.csv").query("strict").copy()


def sources():
    out = {}
    for case, frame in physical.panels("salamander"):
        if case == "test":
            physical.check_test("salamander", frame)
        for stage in frame:
            out["base", case, str(stage)] = frame[stage].astype(str)
    for folder, family, pattern, column in [
        (STRESS, "density150", "*_*.csv", "cluster"),
        (PHYS, "physical195", "physical_*.csv", "density"),
    ]:
        for path in sorted(folder.glob(pattern)):
            if not path.stem.rsplit("_", 1)[-1].isdigit():
                continue
            v = pd.read_csv(path, dtype={column: str}).set_index("image_id")[column]
            out[family, path.stem, "HDBSCAN"] = v
    for path in sorted((DEST / "panels").glob("enriched_*.csv")):
        out["enriched197", path.stem, "HDBSCAN"] = (
            pd.read_csv(path, dtype={"density": str}).set_index("image_id").density
        )
    return out


def certify(group, pop, edges, mode):
    frame = pop if mode == "panel" else pop.loc[list(group)]
    _, clean, conflict, _direct, links = physical.evidence(frame.to_frame(), edges)
    group = set(group)
    names = {i: n for i, n in clean.items() if i in group}
    same = {tuple(sorted((a, b))) for a, b in links if a in group and b in group}
    conf = set(conflict) & group
    return names, same, conf


def collect():
    parent = sources()
    edges = strict_edges()
    design, _control, _target = designs()
    train = {
        f: set(META.identity.loc[s["fit"].union(s["cal"])]) for f, s in design.items()
    }
    rows = []
    for (family, panel, stage), pop in parent.items():
        for g, ids in pop.groupby(pop).groups.items():
            if len(ids) < 12 or not META.orientation.loc[ids].eq("top").all():
                continue
            truth = META.identity.loc[ids].dropna()
            animals = set(truth)
            folds = [f for f, known in train.items() if animals.isdisjoint(known)]
            for mode in ("group", "panel"):
                names, same, conf = certify(ids, pop, edges, mode)
                sorted_ids = sorted(ids)
                n = truth.value_counts()
                true_pairs = int((n * (n - 1) // 2).sum())
                rows.append(
                    {
                        "family": family,
                        "panel": panel,
                        "stage": stage,
                        "group": g,
                        "mode": mode,
                        "photos": len(ids),
                        "members": " ".join(map(str, sorted_ids)),
                        "anchors": " ".join(
                            f"{k}={v.split('_')[-1]}" for k, v in sorted(names.items())
                        ),
                        "distinct": len(set(names.values())),
                        "anchor_photos": len(names),
                        "wrong_anchor": sum(
                            meta != ref
                            for i, ref in names.items()
                            if pd.notna(meta := META.identity.at[i])
                        ),
                        "conflict": len(conf),
                        "same_edges": len(same),
                        "held_folds": " ".join(folds),
                        "fit_overlap": len(animals & train["fold0"]),
                        "known": len(truth),
                        "known_animals": len(animals),
                        "true_pairs": true_pairs,
                        "largest_known": n.max() if len(n) else np.nan,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(DEST / "natural_inventory.csv", index=False)
    print(
        out.query("mode=='group'")
        .groupby("family")
        .apply(
            lambda g: pd.Series(
                {
                    "groups": len(g),
                    "triggered": (g.distinct >= 2).sum(),
                    "held_triggered": (
                        (g.distinct >= 2) & g.held_folds.ne("") & g.known.eq(g.photos)
                    ).sum(),
                }
            )
        )
        .to_string(),
        flush=True,
    )


def scores():
    from experiments.salamander_pore_gallery import scores as old

    ids, models, raw = old()
    threshold = (
        pd.read_csv(F158 / "thresholds.csv")
        .query("variant=='bilateral' and q==.05")
        .set_index("fold")
        .threshold
    )
    vals = np.stack(
        [models[f, "bilateral"] - threshold[f] for f in ("fold0", "fold1", "fold2")]
    ).astype(np.float32)
    np.savez(DEST / "pair_model.npz", ids=ids, values=vals, pigment=raw)


if __name__ == "__main__":
    collect()
    scores()
