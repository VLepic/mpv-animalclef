"""Build a seeded visual audit of the old and new lizard cluster assignments."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_lizard_local import BASELINE, DATA_ROOT, DATASET, OUTPUT, PRIMARY_THRESHOLD


def select_pairs(pairs, baseline):
    rng = np.random.default_rng(2026)
    candidates = pairs.body_cluster_joined
    archived = pairs.baseline_joined
    left_clusters = pairs.left.map(baseline)
    biggest = baseline.value_counts().index[:2]
    samples = []
    used = set()
    groups = [
        ("local_only", candidates & ~archived, 12),
        ("both", candidates & archived, 12),
        ("old_largest_1", archived & ~candidates & (left_clusters == biggest[0]), 8),
        ("old_largest_2", archived & ~candidates & (left_clusters == biggest[1]), 8),
        (
            "near_local_threshold",
            ~candidates
            & pairs.body_verified.between(PRIMARY_THRESHOLD - 2, PRIMARY_THRESHOLD - 1),
            8,
        ),
    ]
    for label, criteria, size in groups:
        available = np.array(
            [index for index in pairs.index[criteria] if index not in used]
        )
        chosen = rng.choice(available, size=min(size, len(available)), replace=False)
        used.update(chosen)
        samples.append(pairs.loc[chosen].assign(stratum=label))
    return (
        pd.concat(samples, ignore_index=True)
        .sample(frac=1, random_state=2026)
        .reset_index(drop=True)
    )


def draw_sheet(path, batch, directory):
    item_w, item_h = 460, 280
    tile_w, tile_h = 212, 232
    sheet = Image.new("RGB", (item_w * 3, item_h * 2), "#fcfcfc")
    draw = ImageDraw.Draw(sheet)
    for position, row in enumerate(batch.itertuples(index=False)):
        x = (position % 3) * item_w + 10
        y = (position // 3) * item_h + 8
        draw.text(
            (x, y),
            f"{row.number:02}   {row.left} / {row.right}",
            fill="#161616",
            font_size=18,
        )
        draw.line((x, y + 26, x + item_w - 23, y + 26), fill="#dddddd", width=1)
        for side, image_id in enumerate((row.left, row.right)):
            with Image.open(directory / f"{image_id}.png") as image:
                tile = ImageOps.contain(image, (tile_w, tile_h))
            origin = x + side * (tile_w + 7)
            sheet.paste(tile, (origin + (tile_w - tile.width) // 2, y + 33))
    sheet.save(path, quality=94)


def main():
    output = OUTPUT / "visual_review"
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(DATA_ROOT / "metadata.csv", dtype="string").fillna("")
    previous = pd.read_csv(BASELINE, dtype="string").set_index("image_id").cluster
    ids = metadata.loc[metadata.dataset.eq(DATASET), "image_id"]
    scores = pd.read_csv(
        OUTPUT / "pair_scores.csv", dtype={"left": "string", "right": "string"}
    )
    audit = select_pairs(scores, previous.loc[ids])
    audit.insert(0, "number", range(1, 1 + len(audit)))
    audit.to_csv(output / "sample.csv", index=False)
    for start in range(0, len(audit), 6):
        batch = audit.iloc[start : start + 6]
        draw_sheet(
            output / f"pairs_{start + 1:02}_{start + len(batch):02}.jpg",
            batch,
            OUTPUT / "crops/body",
        )
    print(audit.stratum.value_counts().to_string())


if __name__ == "__main__":
    main()
