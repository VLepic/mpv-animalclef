"""Read-only comparison of all 500 turtle partitions against scored Kaggle submissions."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from registered import DEST, ROOT

from experiments.confirm_submission import kaggle


def history():
    p = pd.read_csv(DEST / "test_partitions.csv", dtype=str).set_index("image_id")
    wider = DEST / "wider_test_partitions.csv"
    extra = pd.read_csv(wider, dtype=str).set_index("image_id").loc[p.index]
    assert extra[["before", "fixed_one_day"]].equals(p[["before", "fixed_one_day"]])
    p = p.join(extra.drop(columns=["before", "fixed_one_day"]).add_suffix("_wider"))
    ids = p.index
    a, b = np.triu_indices(len(ids), 1)
    possible = {k: p[k].to_numpy()[a] == p[k].to_numpy()[b] for k in p}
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
    assert len(remote) < 200 and len({v["ref"] for v in remote}) == len(remote)
    completed = {
        int(r["ref"]): r for r in remote if r["status"].split(".")[-1] == "COMPLETE"
    }
    old = pd.read_csv(DEST.parent / "179_tied_public_scores/verified_history.csv")
    digest = dict(zip(old.ref, old.csv_sha256))
    for path in (ROOT / "experiments").rglob("kaggle_result*.json"):
        record = json.loads(path.read_text())
        ref = record.get("ref", record.get("submission_id"))
        sha = record.get("downloaded_sha256") or record.get("submission_sha256")
        if ref and sha:
            digest[int(ref)] = sha
    names = {r["fileName"] for r in completed.values()}
    local = {}
    for folder in ("experiments", "outputs", "baseline"):
        for n in names:
            for path in (ROOT / folder).rglob(n):
                if path.is_file() and path.stat().st_size <= 1000000:
                    sha = hashlib.sha256(path.read_bytes()).hexdigest()
                    local[sha] = path
    rows = []
    assertions = []
    seen = np.zeros(len(a), bool)
    details = (
        pd.read_csv(DEST / "wider_direct_matches.csv")
        .query("panel=='test' and base==75 and method=='geometry'")
        .copy()
    )
    details["scored_refs_together"] = 0
    i = ids.get_indexer(details.a.astype(str))
    j = ids.get_indexer(details.b.astype(str))
    assert min(i.min(), j.min()) >= 0
    for col in ("before", "fixed_one_day"):
        sizes = p[col].value_counts()
        details[col + "_size_a"] = sizes.loc[p[col].to_numpy()[i]].to_numpy()
        details[col + "_size_b"] = sizes.loc[p[col].to_numpy()[j]].to_numpy()
    older = (
        pd.read_csv(
            DEST.parent / "168_turtle_cross_side_heads/test_predictions.csv", dtype=str
        )
        .set_index("image_id")
        .loc[ids, "directed_fixed_zero"]
        .to_numpy()
    )
    details["same_168"] = older[i] == older[j]
    for ref, info in completed.items():
        with tempfile.TemporaryDirectory() as work:
            if digest.get(ref) in local:
                file = local[digest[ref]]
                source = "verified_local_csv"
            else:
                tmp = Path(work)
                kaggle("submission-download", ref, "-p", tmp, "-q")
                files = [f for f in tmp.rglob("*") if f.is_file()]
                assert len(files) == 1
                file = files[0]
                source = "downloaded_by_ref"
            data = pd.read_csv(file, dtype=str).set_index("image_id")
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            if ref in digest:
                assert sha == digest[ref]
            assert data.index.is_unique and len(data) == 2409
            y = data.loc[ids, "cluster"].to_numpy()
            relation = y[a] == y[b]
            seen |= relation
            details["scored_refs_together"] += (y[i] == y[j]).astype(int)
            for name, candidate in possible.items():
                rows.append(
                    {
                        "ref": ref,
                        "filename": info["fileName"],
                        "date": info["date"],
                        "method": name,
                        "source": source,
                        "sha256": sha,
                        "concurrent_pairs": int(relation.sum()),
                        "different": int((candidate != relation).sum()),
                    }
                )
    for name, pairs in possible.items():
        if name in ("before", "fixed_one_day"):
            continue
        baseline = possible["before" if name.split("_")[0] == "75" else "fixed_one_day"]
        add = pairs & ~baseline
        assertions.append(
            {
                "method": name,
                "scored_history": len(completed),
                "added": int(add.sum()),
                "added_ever_seen": int((add & seen).sum()),
                "added_never_seen": int((add & ~seen).sum()),
                "closest": min(r["different"] for r in rows if r["method"] == name),
                "equal": sum(r["different"] == 0 for r in rows if r["method"] == name),
            }
        )
    details.to_csv(DEST / "wider_test_pair_history.csv", index=False)
    pd.DataFrame(rows).to_csv(DEST / "history.csv", index=False)
    pd.DataFrame(assertions).to_csv(DEST / "novelty.csv", index=False)
    print(len(completed), "scored submissions", flush=True)


if __name__ == "__main__":
    history()
