"""Read-only comparison with all scored turtle partitions in the Kaggle account."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from study import DEST, OLD

from experiments.confirm_submission import kaggle


def run():
    p = pd.read_csv(DEST / "test_partitions.csv", dtype=str).set_index("image_id")
    ids = p.index
    a, b = np.triu_indices(len(ids), 1)
    mat = {name: col.to_numpy()[a] == col.to_numpy()[b] for name, col in p.items()}
    remote = json.loads(
        kaggle(
            "submissions",
            "animal-clef-26-zcu-fav",
            "--page-size",
            "200",
            "--format",
            "json",
        )
    )
    assert len(remote) < 200 and len({r["ref"] for r in remote}) == len(remote)
    complete = {
        int(row["ref"]): row
        for row in remote
        if row["status"].split(".")[-1] == "COMPLETE"
    }
    cache = pd.read_csv(OLD / "history.csv").drop_duplicates("ref").set_index("ref")
    names = {r["fileName"] for r in complete.values()}
    shas = {}
    for folder in ("experiments", "outputs", "baseline"):
        for path in (DEST.parents[1] / folder).rglob("*.csv"):
            if path.name in names and path.stat().st_size <= 1000000:
                shas[hashlib.sha256(path.read_bytes()).hexdigest()] = path
    rows = []
    split = np.zeros(len(a), int)
    for ref, info in complete.items():
        expected = cache.at[ref, "sha256"] if ref in cache.index else None
        with tempfile.TemporaryDirectory() as work:
            if expected in shas:
                file = shas[expected]
            else:
                kaggle("submission-download", ref, "-p", work, "-q")
                files = [p for p in Path(work).rglob("*") if p.is_file()]
                assert len(files) == 1
                file = files[0]
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            assert expected is None or expected == sha
            data = pd.read_csv(file, dtype=str).set_index("image_id")
            assert len(data) == 2409 and data.index.is_unique
            labels = data.loc[ids, "cluster"].to_numpy()
            together = labels[a] == labels[b]
            split += ~together
            rows.extend(
                {
                    "ref": ref,
                    "filename": info["fileName"],
                    "date": info["date"],
                    "method": name,
                    "sha256": sha,
                    "different": int((together != candidate).sum()),
                }
                for name, candidate in mat.items()
            )
    summary = []
    probes = []
    for name, candidate in mat.items():
        if name in ("before", "fixed_one_day"):
            continue
        base = mat["before" if name.startswith("75_") else "fixed_one_day"]
        cut = base & ~candidate
        assert not (candidate & ~base).any()
        diff = [r["different"] for r in rows if r["method"] == name]
        summary.append(
            {
                "method": name,
                "completed": len(complete),
                "removed": cut.sum(),
                "removed_previously_separate": (cut & (split > 0)).sum(),
                "never_previously_separate": (cut & (split == 0)).sum(),
                "closest": min(diff),
                "same": diff.count(0),
            }
        )
        if name == "75_head_body_fixed_zero":
            probes.extend(
                {
                    "a": ids[i],
                    "b": ids[j],
                    "previously_separate": z,
                    "completed": len(complete),
                }
                for i, j, z in zip(a[cut], b[cut], split[cut])
            )
    pd.DataFrame(rows).to_csv(DEST / "history.csv", index=False)
    pd.DataFrame(summary).to_csv(DEST / "novelty.csv", index=False)
    pd.DataFrame(probes).to_csv(DEST / "control_pair_history.csv", index=False)
    print("scored CSVs", len(complete), flush=True)


if __name__ == "__main__":
    run()
