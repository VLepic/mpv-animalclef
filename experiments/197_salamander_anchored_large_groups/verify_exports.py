"""Read-only full CSV and salamander partition checks against all completed receipts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from export import digest
from source import DEST, META, OUT

from experiments.confirm_submission import kaggle


def run():
    exp = pd.read_csv(DEST / "exports.csv")
    exports = {
        r.file: pd.read_csv(DEST / r.file, dtype=str).set_index("image_id")
        for r in exp.itertuples()
    }
    ref = next(iter(exports.values()))
    species = META.dataset.reindex(ref.index.astype(int)).to_numpy()
    assert not pd.isna(species).any()
    indices = {name: np.flatnonzero(species == name) for name in set(species)}
    a = {name: np.triu_indices(len(ix), 1) for name, ix in indices.items()}

    def fingerprint(frame):
        data = frame.loc[ref.index, "cluster"].to_numpy()
        return {n: data[ix][a[n][0]] == data[ix][a[n][1]] for n, ix in indices.items()}

    partitions = {f: fingerprint(x) for f, x in exports.items()}
    complete = [
        r
        for r in json.loads(
            kaggle(
                "submissions",
                "animal-clef-26-zcu-fav",
                "--page-size",
                "200",
                "--format",
                "json",
            )
        )
        if r["status"].split(".")[-1] == "COMPLETE"
    ]
    assert len(complete) < 200
    prior = (
        pd.read_csv(OUT / "192_turtle_within_group_heads/history.csv")
        .drop_duplicates("ref")
        .set_index("ref")
    )
    names = {r["fileName"] for r in complete}
    files = {}
    for sub in ("experiments", "baseline", "outputs"):
        for p in (DEST.parents[1] / sub).rglob("*.csv"):
            if p.name in names and p.stat().st_size <= 1000000:
                files[digest(p)] = p
    marked = (
        pd.read_csv(DEST / "test_members.csv", dtype=str).query("stage=='107'").image_id
    )
    sal = "SalamanderID2025"
    group = ref.index[indices[sal]].isin(marked)
    inside = group[a[sal][0]] & group[a[sal][1]]
    wininfo = json.loads(
        (
            OUT / "107_salamander_density_repeats/odevzdani/kaggle_result.json"
        ).read_text()
    )
    winner = pd.read_csv(
        OUT / "107_salamander_density_repeats/odevzdani" / wininfo["fileName"],
        dtype=str,
    ).set_index("image_id")
    w = fingerprint(winner)
    giant = []
    snapshot = {}
    rows = []
    for entry in complete:
        key = int(entry["ref"])
        wanted = prior.sha256.get(key)
        with tempfile.TemporaryDirectory() as work:
            if wanted in files:
                csv = files[wanted]
            else:
                kaggle("submission-download", key, "-p", work, "-q")
                download = [p for p in Path(work).rglob("*") if p.is_file()]
                assert len(download) == 1
                csv = download[0]
            history = pd.read_csv(csv, dtype=str).set_index("image_id")
            assert len(history) == len(ref) == 2409 and history.index.is_unique
            past = fingerprint(history)
            h = hashlib.sha256()
            for dataset, arr in sorted(past.items()):
                h.update(np.packbits(arr[~inside] if dataset == sal else arr).tobytes())
            snapshot[key] = past[sal][inside]
            giant.append(
                {
                    "ref": key,
                    "date": entry["date"],
                    "score": entry["publicScore"],
                    "within_separate": int((~past[sal][inside]).sum()),
                    "other_sal_changed": int(
                        (past[sal][~inside] != w[sal][~inside]).sum()
                    ),
                    "other_species_changed": sum(
                        (past[s] != w[s]).sum() for s in past if s != sal
                    ),
                    "outer_hash": h.hexdigest(),
                }
            )
            for f, vec in partitions.items():
                diff = {n: int(np.count_nonzero(z != past[n])) for n, z in vec.items()}
                rows.append(
                    {
                        "file": f,
                        "ref": key,
                        "sha256": digest(csv),
                        "whole": sum(diff.values()),
                        "salamanders": diff["SalamanderID2025"],
                    }
                )
    summary = pd.DataFrame(giant)
    summary.to_csv(DEST / "historical_giant.csv", index=False)
    contrasts = []
    from itertools import combinations

    for _, rows_same in summary.groupby("outer_hash"):
        for l, r in combinations(rows_same.itertuples(), 2):
            d = int((snapshot[l.ref] != snapshot[r.ref]).sum())
            if d:
                contrasts.append(
                    {
                        "ref_a": l.ref,
                        "ref_b": r.ref,
                        "within_different": d,
                        "score_change": float(r.score) - float(l.score),
                    }
                )
    pd.DataFrame(
        contrasts, columns=["ref_a", "ref_b", "within_different", "score_change"]
    ).to_csv(DEST / "historical_isolated_giant.csv", index=False)
    pd.DataFrame(rows).to_csv(DEST / "submission_history.csv", index=False)


if __name__ == "__main__":
    run()
