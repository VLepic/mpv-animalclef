"""Grade locked visual choices against image identity labels."""

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent


def main():
    key = pd.read_csv(OUT / "key.csv")
    answers = pd.read_csv(OUT / "answers.csv")
    assert set(answers.case) == set(key.case) == set(range(1, 13))
    df = key.merge(answers, validate="one_to_one", on="case")
    assert df.choice.isin(["A", "B", "C", "NONE"]).all()
    df["present"] = df.truth != "NONE"
    df["accepted"] = df.choice != "NONE"
    df["correct"] = df.truth == df.choice
    tp = int((df.correct & df.present).sum())
    tn = int((df.correct & ~df.present).sum())
    report = {
        "cases": len(df),
        "with_partner": int(df.present.sum()),
        "without_partner": int((~df.present).sum()),
        "correct_links": tp,
        "wrong_identity_with_partner": int(
            (df.present & df.accepted & ~df.correct).sum()
        ),
        "missed_by_abstention": int((df.present & ~df.accepted).sum()),
        "correct_rejections": tn,
        "false_links_without_partner": int((~df.present & df.accepted).sum()),
        "accepted": int(df.accepted.sum()),
        "correct": int(df.correct.sum()),
        "precision_accepted": tp / df.accepted.sum() if df.accepted.any() else None,
    }
    df.to_csv(OUT / "graded.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
