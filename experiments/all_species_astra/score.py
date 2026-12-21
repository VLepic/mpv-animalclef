"""Replay vetoes against the frozen partitions, counting photo relations as well as ARI."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.all_species_astra.bridges import graph
from experiments.all_species_astra.prepare import META, OUT, PREV


def count(base, pred):
    y = META.loc[base.index, "identity"]
    before = base.to_numpy()
    old = np.equal.outer(before, before)
    now = np.equal.outer(pred, pred)
    changed = np.triu(old ^ now, 1)
    gain = changed & now
    loss = changed & old
    result = {
        "photos": len(y),
        "groups": len(set(pred)),
        "added": int(gain.sum()),
        "removed": int(loss.sum()),
    }
    if y.notna().all():
        same = np.equal.outer(y.to_numpy(), y.to_numpy())
        result.update(
            ari=adjusted_rand_score(y, pred),
            added_tp=int((gain & same).sum()),
            added_fp=int((gain & ~same).sum()),
        )
    return result


def main():
    queue = pd.concat(
        [pd.read_csv(OUT / "queue.csv"), pd.read_csv(OUT / "bridges.csv")],
        ignore_index=True,
    )
    fresh = pd.read_csv(OUT / "answers.csv")
    archive = []
    for r in queue.dropna(subset=["archive"]).itertuples():
        for s in pd.read_csv(PREV / r.archive / "answers.csv").itertuples():
            if s.case == int(r.old_case):
                archive.append(
                    {
                        "case": r.case,
                        "stage": s.mode,
                        "decision": s.decision,
                        "reason": s.reason,
                    }
                )
    reviews = pd.concat([fresh, pd.DataFrame(archive)], ignore_index=True)
    assert not reviews.duplicated(["stage", "case"]).any()
    reviews.to_csv(OUT / "all_answers.csv", index=False)
    for stage in ("pair", "context"):
        queue[stage] = queue.case.map(
            reviews[reviews.stage.eq(stage)].set_index("case").decision
        )
    assert queue.pair.isin(["CONFIRM", "UNCERTAIN", "REJECT"]).all()
    expect = (queue.extra_a.notna() | queue.extra_b.notna()) & queue.pair.ne("REJECT")
    assert queue.loc[expect, "context"].isin(["VETO", "SUPPORT", "UNKNOWN"]).all()
    queue["both"] = queue.pair.ne("REJECT") & queue.context.ne("VETO")
    queue["same"] = (
        META.identity.loc[queue.a].to_numpy() == META.identity.loc[queue.b].to_numpy()
    )
    queue["same"] = queue.same.astype("boolean").mask(
        queue.role.isin(["test", "bridge"])
    )
    queue.to_csv(OUT / "graded.csv", index=False)
    bases = pd.read_csv(OUT / "bases.csv", dtype={"base": str})
    results = []
    for (species, role), part in queue[queue.role != "control"].groupby(
        ["species", "role"]
    ):
        base = (
            bases[
                (bases.species == species)
                & (bases.role == ("test" if role == "bridge" else role))
            ]
            .set_index("image_id")
            .base
        )
        for method, keep in {
            "base": part.case < 0,
            "local": part.case > 0,
            "clear_reject": part.pair.ne("REJECT"),
            "reject_and_extra": part.both,
            "confirm_only": part.pair.eq("CONFIRM"),
        }.items():
            pred = base.copy()
            if role == "bridge":
                g = graph()
                if method != "base":
                    g.remove_edges_from(
                        part.loc[~keep, ["a", "b"]].itertuples(index=False, name=None)
                    )
                for group in nx.connected_components(g):
                    pred.loc[list(group)] = str(min(group))
            else:
                used = set()
                for r in part[keep].itertuples():
                    a, b = base.at[r.a], base.at[r.b]
                    assert a != b and not ({a, b} & used)
                    used.update((a, b))
                    pred.loc[base == b] = a
            results.append(
                dict(
                    species=species,
                    role=role,
                    method=method,
                    kept=int(keep.sum())
                    if role != "bridge" or method != "base"
                    else len(part),
                    **count(base, pred.to_numpy()),
                )
            )
    out = pd.DataFrame(results)
    out.to_csv(OUT / "metrics.csv", index=False)
    control = (
        queue[queue.role == "control"]
        .groupby(["species", "same", "pair"])
        .size()
        .rename("n")
        .reset_index()
    )
    control.to_csv(OUT / "controls.csv", index=False)
    print(
        out[out.method.isin(["local", "clear_reject", "reject_and_extra"])].to_string(
            index=False
        )
    )
    print(control.to_string(index=False))


if __name__ == "__main__":
    main()
