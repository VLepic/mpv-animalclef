"""Construct a blinded comparison of the retrieved positives and hard same-query negatives."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.hsu_reproduction.data import DATA
from experiments.post40.salamanders import RECORDS
from experiments.salamander_crossview_miew.evaluate import archived_score, shortlist
from experiments.salamander_crossview_miew.train import PREV, rows_for_run

OUT = Path(__file__).resolve().parent
TILE = (510, 215)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)


def prepare():
    rows = rows_for_run()
    idx = np.flatnonzero(rows.role == "eval")
    sim = archived_score(rows)[np.ix_(idx, idx)]
    g = rows.iloc[idx].reset_index(drop=True)
    labels = (
        pd.read_csv(PREV / "holdout.csv")
        .set_index("image_id")
        .loc[g.image_id, "split_veto"]
        .to_numpy()
    )
    view, identity = g.orientation.to_numpy(), g.identity.to_numpy()
    pairs = shortlist(sim, sim, view, 6).query("cross and candidate")
    pairs = pairs[labels[pairs.i] != labels[pairs.j]]
    pool = {}
    for p in pairs.itertuples():
        t, s = (p.i, p.j) if view[p.i] == "top" else (p.j, p.i)
        pool.setdefault(t, []).append(s)
    cases = []
    for t, sides in pool.items():
        wrong = [s for s in sides if identity[t] != identity[s]]
        if not wrong:
            continue
        negative = max(wrong, key=lambda k: sim[t, k])
        for pos in (s for s in sides if identity[s] == identity[t]):
            cases.append((t, pos, negative))
    rng = np.random.default_rng(51)
    rng.shuffle(cases)
    assert len(cases) == 19 and len(set(cases)) == 19
    records = []
    for n, (t, pos, neg) in enumerate(cases, 1):
        correct = str(rng.choice(["A", "B"]))
        a, b = (pos, neg) if correct == "A" else (neg, pos)
        records.append(
            {
                "case": n,
                "top": int(g.image_id[t]),
                "A": int(g.image_id[a]),
                "B": int(g.image_id[b]),
                "truth": correct,
                "positive_score": float(sim[t, pos]),
                "negative_score": float(sim[t, neg]),
                "identity": identity[t],
            }
        )
    return pd.DataFrame(records), g.set_index("image_id")


def photo(idx, frame):
    with Image.open(DATA / frame.loc[idx, "path"]) as src:
        x, y, u, v = RECORDS[idx]["crop_box"]
        return src.crop((x, y, u, v)).convert("RGB")


def main():
    cases, g = prepare()
    cases.to_csv(OUT / "key.csv", index=False)
    for start in range(0, len(cases), 4):
        subset = cases.iloc[start : start + 4]
        page = Image.new("RGB", (TILE[0] * 3, (TILE[1] + 34) * len(subset)), "#181818")
        draw = ImageDraw.Draw(page)
        for row_no, case in enumerate(subset.itertuples()):
            for col, (key, idx) in enumerate(
                [("shora", case.top), ("A", case.A), ("B", case.B)]
            ):
                tile = ImageOps.contain(photo(idx, g), TILE)
                left, top = col * TILE[0], row_no * (TILE[1] + 34)
                draw.text((left + 10, top + 3), f"{case.case:02}   {key}", font=FONT)
                page.paste(
                    tile,
                    (
                        left + (TILE[0] - tile.width) // 2,
                        top + 32 + (TILE[1] - tile.height) // 2,
                    ),
                )
        page.save(OUT / f"panel_{start // 4 + 1}.jpg", quality=94)


if __name__ == "__main__":
    main()
