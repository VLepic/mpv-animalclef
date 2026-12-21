"""Offline replay of every outcome for the single archived149 cut. No Kaggle calls."""

from contextlib import redirect_stdout
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import conditional_submission as queue
from experiments import planned_submission as upload
from experiments import tied_submission as tied
from experiments.graphs import META, OUT

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "odevzdani"
SOURCES = {
    107: "2d6f5e623d616c86f9c4c59bc4b4177a5b0373de59e20427a16a563ed06cbc32",
    146: "3c99eb9bd1a1022e391f18737ca242c9dab9cfc1fcfa8ca400f2e7dd5575fd22",
}
SPECIES = "SalamanderID2025"


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect_export(path, parent, stage, members, targets, references, archived):
    current = tied.read_csv(path)
    base = tied.read_csv(parent)
    salamanders = targets.index
    outside = current.index.difference(members)
    assert len(current) == 2409 and current.index.equals(base.index)
    assert META.dataset.loc[current.index].eq(SPECIES).sum() == len(salamanders) == 689
    assert base.loc[outside].equals(current.loc[outside])
    assert tied.digest(base.loc[salamanders]) == tied.digest(targets[str(stage)])
    assert tied.digest(current.loc[salamanders]) == tied.digest(
        targets[f"{stage}_archived149"]
    )
    assert current.loc[salamanders].equals(archived[stage].loc[salamanders])
    assert (current != base).sum() == 46 and base.loc[members].nunique() == 1
    assert set(base.index[base.eq(base[members[0]])]) == set(members)
    assert sorted(current.loc[members].value_counts()) == [1] * 24 + [2] * 4 + [
        3
    ] * 2 + [4] * 2 + [6]
    left, right = np.triu_indices(len(salamanders), 1)
    before, after = (x.loc[salamanders].to_numpy() for x in (base, current))
    orig = before[left] == before[right]
    result = after[left] == after[right]
    assert np.count_nonzero(orig & ~result) == 1289 and not np.any(~orig & result)
    changed = np.flatnonzero(orig != result)
    assert (
        salamanders[left[changed]].isin(members).all()
        and salamanders[right[changed]].isin(members).all()
    )
    for a, b in references:
        assert current[a] == current[b]
    assert current[5445] != current[5568]
    transitions = set(zip(salamanders[left[changed]], salamanders[right[changed]], strict=True))
    return current, transitions


def check_guard(folder, window, csv, row, plan, history):
    # Exercise the actual pre-POST guard. Every network entry point it can call is substituted.
    upload.store(folder / "window.json", window)
    pd.DataFrame([row]).to_csv(folder / window["checked_exports"], index=False)
    renamed = tied.read_csv(csv).map(lambda value: "renamed_" + value)

    def fake_history(partitions, rows):
        assert rows == []
        alternate = pd.DataFrame(
            [{"partition": partitions.fingerprint_csv(renamed), "ref": 12345}]
        )
        return (
            pd.concat([history, alternate], ignore_index=True) if duplicate else history
        )

    with patch.object(tied, "live_history", return_value=[{"status": "PENDING"}]):
        assert queue.checked_export_guard(folder, plan) == "waiting_for_scoring"
    with (
        patch.object(tied, "live_history", return_value=[]),
        patch.object(tied, "verified_history", side_effect=fake_history),
    ):
        duplicate = False
        assert queue.checked_export_guard(folder, plan) is None
        duplicate = True
        assert queue.checked_export_guard(folder, plan) == "already_scored"
        assert queue.read(folder / "duplicate.json")["refs"] == [12345]


def check_post(folder, plan):
    # No subprocess: the mocked API records the arguments and returns a synthetic acknowledgement.
    calls = []
    today = []

    def fake_kaggle(action, *args):
        if action == "submissions":
            return pd.DataFrame(
                [
                    {
                        "ref": plan["parent_ref"],
                        "date": "2026-12-12T10:00:00+00:00",
                        "publicScore": "0.61171",
                        "fileName": "simulated_parent.csv",
                    },
                    *today,
                ]
            ).to_json(orient="records")
        if action == "submission-limits":
            return "Remaining today: 2"
        assert action == "submit" and args == (
            upload.COMP,
            "-f",
            folder / plan["filename"],
            "-m",
            "",
            "-q",
        )
        calls.append(action)
        return "mocked"

    now = upload.moment("2026-12-13T17:00:01+00:00")
    with patch.object(upload, "kaggle", side_effect=fake_kaggle):
        assert upload.check(folder, upload.moment("2026-12-13T16:59:59+00:00"), True) == "scheduled"
        assert upload.check(folder, upload.moment(plan["window_end_utc"]), True) == "window_closed"
        today.extend(
            dict(ref=num, date=now.isoformat(), publicScore="0.60", fileName=f"prior_{num}.csv")
            for num in (4001, 4002)
        )
        assert upload.check(folder, now, True) == "daily_plan_used" and not calls
        today.clear()
        assert (
            upload.check(folder, now, True, lambda f, p: "already_scored")
            == "already_scored"
            and not calls
        )
        assert upload.check(
            folder, now, True, lambda f, p: None
        ) == "awaiting_receipt" and calls == ["submit"]
        assert upload.check(
            folder, now, True, lambda f, p: None
        ) == "awaiting_receipt" and calls == ["submit"]


def main():
    window = queue.read(FOLDER / "window.json")
    assert window["not_before_utc"] == "2026-12-13T17:00:00+00:00"
    assert (
        window["window_end_utc"] == "2026-12-14T00:00:00+00:00"
        and window["daily_plan_limit"] == 2
    )
    assert [int(name.split("_")[0]) for name in window["previous"]] == [146, 172, 189]
    root = queue.verified(OUT / window["origin"])
    assert root[0]["ref"] == 59720272 and root[0]["publicScore"] == "0.61171"
    assert (
        root[0]["downloaded_sha256"]
        == "2a800c76baf4e615656b223f308ab370d7c144870347758e809cd227d6d7f494"
    )
    assert [
        window["candidate"],
        window["replace_previous_species"]["replacement_candidate"],
    ] == [f"{HERE.name}/po_{stage}/pigment149" for stage in SOURCES]
    archived = {}
    for stage, digest in SOURCES.items():
        path = HERE / f"po_{stage}" / "pigment149"
        manifest = queue.read(path / "manifest.json")
        assert manifest["sha256"] == hashfile(path / manifest["filename"]) == digest
        assert manifest["base_sha256"] == root[0]["downloaded_sha256"]
        archived[stage] = tied.read_csv(path / manifest["filename"])
    targets = pd.read_csv(HERE / "test_partitions.csv").set_index("image_id")
    membership = pd.read_csv(HERE / "test_members.csv")
    members = membership.query("stage==107").image_id.tolist()
    assert len(set(members)) == 52 and set(members) == set(
        membership.query("stage==146").image_id
    )
    edges = [
        pd.read_csv(OUT / "194_visual_recaptures/salamander_matches.csv"),
        pd.read_csv(OUT / "196_salamander_capture_alignment/selected.csv"),
    ]
    direct = pd.concat(
        [
            e.loc[e.strict & e.a.isin(members) & e.b.isin(members), ["a", "b"]]
            for e in edges
        ]
    )
    references = {
        tuple(sorted(pair)) for pair in direct.itertuples(index=False, name=None)
    }
    assert references
    history = pd.read_csv(tied.study.DEST / "verified_history.csv")
    assert history.ref.is_unique and len(history) >= 28
    pair_history = pd.read_csv(HERE / "submission_history.csv")
    for stage in SOURCES:
        subset = pair_history[
            pair_history.file.str.startswith(f"po_{stage}/pigment149/")
        ]
        assert (
            set(subset.ref).issubset(history.ref)
            and len(subset) >= 28
            and subset.salamanders.min() > 0
        )
        assert (
            subset.set_index("ref").sha256
            == history.set_index("ref").loc[subset.ref, "csv_sha256"]
        ).all()

    states = tied.States()
    # This Cartesian product also covers historical 179 branches which can no longer occur.
    before_197 = [list(group) for group in states.labels]
    before_197[2] = ['original','density','spots','density_spots']
    planned = {states.fingerprint(variant) for variant in product(*before_197)}
    rows = []
    removed_pairs = None
    with TemporaryDirectory(dir=HERE) as tmp, redirect_stdout(StringIO()):
        work = Path(tmp)
        for scenario, outcomes in enumerate(product((-1, 0, 1), repeat=3)):
            parent = root
            previous = []
            stage_folders = []
            for step, (configured, delta) in enumerate(
                zip(window["previous"], outcomes, strict=True)
            ):
                folder = work / f"{scenario}_{step}"
                folder.mkdir()
                predecessor_window = queue.read(OUT / configured / "window.json")
                staged = queue.prepare(folder, predecessor_window, parent)
                changed = folder / staged["filename"]
                previous.append(str(folder))
                stage_folders.append(folder)
                assert staged["parent_ref"] == parent[0]["ref"]
                score = Decimal(parent[0]["publicScore"]) + Decimal(".001") * delta
                receipt = {
                    "ref": 700000 + scenario * 10 + step,
                    "fileName": changed.name,
                    "publicScore": str(score),
                    "status": "SubmissionStatus.COMPLETE",
                    "downloaded_sha256": hashfile(changed),
                }
                upload.store(folder / "kaggle_result.json", receipt)
                upload.store(folder / "plan.json", dict(staged, state="complete"))
                if delta > 0:
                    parent = receipt, changed
            simulated = dict(window, previous=previous)
            chosen = queue.choose(simulated)
            assert chosen == parent
            pending = stage_folders[-1] / "plan.json"
            completed = queue.read(pending)
            upload.store(pending, dict(completed, state="awaiting_receipt"))
            assert queue.choose(simulated) is None
            upload.store(pending, completed)
            folder = work / f"{scenario}_final"
            staged = queue.prepare(folder, window, chosen)
            csv = folder / staged["filename"]
            stage = 146 if outcomes[0] > 0 else 107
            current, removed = inspect_export(
                csv, chosen[1], stage, members, targets, references, archived
            )
            if removed_pairs is None:
                removed_pairs = removed
            assert removed == removed_pairs
            signature = states.fingerprint_csv(current)
            assert (
                signature not in planned and not history.partition.eq(signature).any()
            )
            assert (
                not history.filename.eq(csv.name).any()
                and not history.csv_sha256.eq(hashfile(csv)).any()
            )
            assert staged["parent_ref"] == chosen[0]["ref"]
            manifest = queue.read(folder / "manifest.json")
            assert hashfile(csv) == manifest["sha256"] == staged["sha256"]
            assert hashfile(chosen[1]) == manifest["base_sha256"]
            if outcomes[1] <= 0 and outcomes[2] <= 0:
                assert staged["sha256"] == SOURCES[stage]
            row = {
                "parent": chosen[1].name,
                "parent_sha256": manifest["base_sha256"],
                "filename": csv.name,
                "sha256": staged["sha256"],
                "partition": signature,
                "salamander_source": stage,
                "changed_rows": 46,
                "removed": 1289,
                "added": 0,
                "other_rows": 0,
                "parts": 33,
            }
            rows.append(
                dict(
                    result_146=outcomes[0],
                    result_172=outcomes[1],
                    result_189=outcomes[2],
                    **row,
                )
            )
            if scenario == 0:
                check_guard(folder, window, csv, row, staged, history)
                check_post(folder, staged)
    replay = pd.DataFrame(rows)
    candidates = replay.drop(
        columns=["result_146", "result_172", "result_189"]
    ).drop_duplicates()
    assert len(replay) == 27 and len(candidates) == 8
    for col in ("parent", "parent_sha256", "filename", "sha256", "partition"):
        assert candidates[col].is_unique
    with TemporaryDirectory(dir=FOLDER) as staging:
        for data, name in [(replay, "offline_checks.csv"), (candidates, window["checked_exports"])]:
            path = Path(staging) / name
            data.to_csv(path, index=False)
            path.replace(FOLDER / name)
    print(
        f"{len(replay)} outcomes, {len(candidates)} reachable exports, {len(history)} scored submissions, "
        f"{len(planned)} previous method combinations, {len(references)} strict within-group direct edges, "
        "1289 removed, 0 added, 0 other rows. Guard and empty note verified with mock inputs."
    )


if __name__ == "__main__":
    main()
