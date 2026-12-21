"""Local-only CSVs on scored receipt 59720272, optionally carrying salamander step 146."""

import hashlib
import json

import numpy as np
import pandas as pd
from source import DEST, META, OUT


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run():
    origin = OUT / "107_salamander_density_repeats/odevzdani"
    receipt = json.loads((origin / "kaggle_result.json").read_text())
    winner = origin / receipt["fileName"]
    assert receipt["ref"] == 59720272 and digest(winner) == receipt["downloaded_sha256"]
    archived = OUT / "146_salamander_majority/s_opakovanou_hustotou"
    manifest = json.loads((archived / "manifest.json").read_text())
    later = archived / manifest["filename"]
    assert digest(later) == manifest["sha256"]
    p = pd.read_csv(DEST / "test_partitions.csv", dtype=str).set_index("image_id")
    rows = pd.read_csv(winner, dtype=str).set_index("image_id")
    alt = pd.read_csv(later, dtype=str).set_index("image_id")
    assert (
        len(rows) == len(alt) == 2409
        and rows.index.equals(alt.index)
        and rows.index.is_unique
    )
    sal = p.index
    t = (
        pd.read_csv(DEST / "test_members.csv", dtype=str)
        .query("stage=='107'")
        .image_id.to_list()
    )
    assert len(t) == 52 and len(sal) == 689
    assert (META.dataset.loc[sal.astype(int)] == "SalamanderID2025").all()
    a, b = np.triu_indices(689, 1)
    records = []
    for stage in ["107", "146"]:
        parental = rows.copy()
        if stage == "146":
            parental.loc[sal, "cluster"] = alt.loc[sal, "cluster"]
        base = parental.cluster.loc[sal].to_numpy()
        assert np.array_equal(
            base[a] == base[b], p[stage].to_numpy()[a] == p[stage].to_numpy()[b]
        )
        assert parental.loc[t, "cluster"].nunique() == 1
        for method, tag, description, expected in [
            ("calibrated", "pory158", "pory_a_pigment", 454),
            ("archived149", "pigment149", "shoda_tela_a_pigmentu", 1289),
        ]:
            target = p[f"{stage}_{method}"]
            part = target.loc[t]
            groups = part.groupby(part).groups
            ordered = sorted(groups.values(), key=lambda g: (-len(g), min(map(int, g))))
            finished = parental.copy()
            original = parental.cluster.loc[t[0]]
            for k, sub in enumerate(ordered[1:], 1):
                label = f"{original}_197_{tag}_{k}"
                assert label not in set(parental.cluster)
                finished.loc[sub, "cluster"] = label
            out = finished.loc[sal, "cluster"].to_numpy()
            new = target.to_numpy()
            assert np.array_equal(out[a] == out[b], new[a] == new[b])
            assert (
                (
                    finished.loc[~finished.index.isin(t)]
                    == parental.loc[~parental.index.isin(t)]
                )
                .all()
                .all()
            )
            assert (
                (
                    finished.loc[~finished.index.isin(sal)]
                    == rows.loc[~rows.index.isin(sal)]
                )
                .all()
                .all()
            )
            removed = ((base[a] == base[b]) & (out[a] != out[b])).sum()
            added = ((base[a] != base[b]) & (out[a] == out[b])).sum()
            assert removed == expected and added == 0
            folder = DEST / f"po_{stage}" / tag
            folder.mkdir(parents=True, exist_ok=True)
            name = f"mloci_velka_skupina_{description}_po_{stage}.csv"
            file = folder / name
            finished.reset_index().to_csv(file, index=False)
            reload = pd.read_csv(file, dtype=str).set_index("image_id")
            assert reload.equals(finished)
            item = {
                "filename": name,
                "sha256": digest(file),
                "base_ref": 59720272,
                "base_sha256": digest(winner),
                "salamander_predecessor": stage,
                "source146_sha256": digest(later) if stage == "146" else None,
                "removed": int(removed),
                "added": 0,
                "photos_in_group": 52,
                "parts": sorted((len(i) for i in ordered), reverse=True),
                "changed_rows": int((finished.cluster != parental.cluster).sum()),
                "local_only": True,
            }
            (folder / "manifest.json").write_text(json.dumps(item, indent=2) + "\n")
            records.append(
                dict(
                    stage=stage, method=method, file=str(file.relative_to(DEST)), **item
                )
            )
    pd.DataFrame(records).to_csv(DEST / "exports.csv", index=False)


if __name__ == "__main__":
    run()
