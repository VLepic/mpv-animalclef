"""Apply the blind cascade to the locked competition queue and check the output partition."""

import json

import numpy as np
import pandas as pd

from experiments.lynx_patch_matching.run import merge
from experiments.salamander_astra_checks.prepare import OUT
from experiments.salamander_crossview_miew.train import PREV


def main():
    folder = OUT / "test"
    answers = pd.read_csv(folder / "answers.csv")
    assert not answers.duplicated(["case", "mode"]).any()
    proposals = pd.read_csv(folder / "proposals.csv")
    pair = answers.query("mode == 'pair'").set_index("case").decision
    context = answers.query("mode == 'context'").set_index("case").decision
    assert set(pair.index) == set(proposals.case)
    assert set(pair) <= {"CONFIRM", "UNCERTAIN", "REJECT"}
    proposals["pair"] = proposals.case.map(pair)
    eligible = proposals.pair.eq("CONFIRM") & proposals[
        ["extra_a", "extra_b"]
    ].notna().any(axis=1)
    assert set(proposals.loc[eligible, "case"]) == set(context.index)
    assert set(context) <= {"UNKNOWN", "SUPPORT", "VETO"}
    proposals["context"] = proposals.case.map(context)
    selected = proposals[proposals.pair.eq("CONFIRM") & ~proposals.context.eq("VETO")]
    baseline = pd.read_csv(PREV / "submission_unordered_spots.csv").set_index(
        "image_id"
    )
    assert baseline.index.is_unique
    ids = (
        pd.read_csv(PREV / "split.csv")
        .query("role == 'test'")
        .sort_values("source_sha256")
        .image_id.to_numpy()
    )
    assert len(ids) == len(set(ids)) == 689
    assert np.array_equal(ids[proposals.i], proposals.top) and np.array_equal(
        ids[proposals.j], proposals.right
    )
    labels = baseline.loc[ids, "cluster"].to_numpy()
    other = baseline.index.difference(ids)
    assert set(labels).isdisjoint(baseline.loc[other, "cluster"])
    final = merge(labels, selected, "score", -np.inf)
    result = baseline.copy()
    result.loc[ids, "cluster"] = final
    assert result.index.equals(baseline.index) and result.loc[other].equals(
        baseline.loc[other]
    )
    before = np.equal.outer(labels, labels)
    after = np.equal.outer(final, final)
    assert np.all(~before | after)
    proposals["linked_after_review"] = final[proposals.i] == final[proposals.j]
    proposals.to_csv(folder / "decisions.csv", index=False)
    summary = {
        "photos": len(ids),
        "reviewed": len(pair),
        "pair_verdicts": pair.value_counts().to_dict(),
        "extra_reviews": len(context),
        "accepted_proposals": len(selected),
        "merges": len(set(labels)) - len(set(final)),
        "new_relations": int(np.count_nonzero(after & ~before) // 2),
        "truth_available": False,
        "submission_file": None,
    }
    if summary["merges"]:
        dest = folder / "submission_astra.csv"
        result.to_csv(dest)
        summary["submission_file"] = dest.name
    (folder / "outcome.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
