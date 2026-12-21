"""Audit GPS and masked background as cues for reviewing lizard pairs."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from experiments.hsu_reproduction.data import DATA, LIZARD, ROOT

OUT = Path(__file__).resolve().parent
GRAPH = ROOT / "experiments/results/07_lizard_hsu_graph"
CROPS = GRAPH / "crops"


def angle(parts, direction):
    d, m, s = map(float, parts)
    return np.radians((d + m / 60 + s / 3600) * (-1 if direction in ("S", "W") else 1))


def main():
    rows = (
        pd.read_csv(DATA / "metadata.csv")
        .loc[lambda x: x.dataset.eq(LIZARD)]
        .set_index("image_id")
    )
    manifest = json.loads((CROPS / "manifest.json").read_text())["images"]
    coordinates, histograms = [], []
    for ident, row in rows.iterrows():
        with Image.open(DATA / row.path) as im:
            gps = im.getexif().get_ifd(34853)
            coordinates.append(
                [angle(gps[2], gps[1]), angle(gps[4], gps[3])]
                if {1, 2, 3, 4} <= gps.keys()
                else [np.nan] * 2
            )
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        details = manifest[str(ident)]
        x, y, X, Y = details["crop_box"]
        h, w = details["source_shape"]
        assert rgb.size == (w, h)
        animal = np.zeros((h, w), np.uint8)
        animal[y:Y, x:X] = cv2.imread(str(CROPS / f"body_mask/{ident}.png"), 0)
        background = cv2.bitwise_not(cv2.dilate(animal, np.ones((15, 15), np.uint8)))
        lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2LAB)
        hist = cv2.calcHist(
            [lab], [0, 1, 2], background, [8, 8, 8], [0, 256] * 3
        ).ravel()
        histograms.append(np.sqrt(hist / hist.sum()))
    pairs = pd.read_csv(GRAPH / "pair_scores.csv")
    i, j = (rows.index.get_indexer(pairs[k]) for k in ("left", "right"))
    assert min(i) >= 0 and min(j) >= 0
    lat, lon = np.asarray(coordinates).T
    placeholder = (lat == 0) & (lon == 0)
    lat[placeholder] = lon[placeholder] = np.nan
    hav = (
        np.sin((lat[i] - lat[j]) / 2) ** 2
        + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[i] - lon[j]) / 2) ** 2
    )
    pairs["meters"] = 2 * 6371000 * np.arcsin(np.sqrt(hav))
    hist = np.stack(histograms)
    pairs["background"] = (hist @ hist.T)[i, j]
    labels = (
        pd.read_csv(
            ROOT
            / "experiments/post40/turtles/competition_hardnet2/submission_turtle_hardnet_second.csv"
        )
        .set_index("image_id")
        .cluster
    )
    pairs["together"] = (
        labels.loc[pairs.left].to_numpy() == labels.loc[pairs.right].to_numpy()
    )
    print("gps", np.isfinite(lat).sum())
    for label, mask in {
        "all": pairs.left.notna(),
        "gps": pairs.meters.notna(),
        "within50": pairs.meters.le(50),
        "highest_bg_1pct": pairs.background.ge(pairs.background.quantile(0.99)),
    }.items():
        print(label, int(mask.sum()), int(pairs.loc[mask, "together"].sum()))
    print(
        "meters among gps-backed cluster pairs",
        pairs.loc[pairs.together, "meters"].describe().round(1).to_dict(),
    )
    # Rank using both body matchers; retain unmerged pairs with geographic or background support.
    rank = lambda k: pairs[k].rank(pct=True)
    pairs["body_rank"] = (rank("aliked_matches") + rank("sift_matches")) / 2
    short = pairs.loc[
        ~pairs.together
        & ((pairs.meters <= 50) | (pairs.background >= pairs.background.quantile(0.99)))
    ].sort_values("body_rank", ascending=False)
    short = short[
        [
            "left",
            "right",
            "aliked_matches",
            "sift_matches",
            "meters",
            "background",
            "body_rank",
        ]
    ].head(12)
    short.round(4).to_csv(OUT / "review.csv", index=False)
    print(short.head(5).to_string(index=False))
    sheet = Image.new("RGB", (840, 3 * 264), "white")
    draw = ImageDraw.Draw(sheet)
    for n, p in enumerate(short.head(3).itertuples()):
        for col, ident in enumerate((p.left, p.right)):
            for off, photo in (
                (0, DATA / rows.loc[ident, "path"]),
                (1, CROPS / f"body/{ident}.png"),
            ):
                with Image.open(photo) as im:
                    img = ImageOps.exif_transpose(im).convert("RGB")
                    img.thumbnail((205, 230))
                    px = col * 420 + off * 208
                    sheet.paste(img, (px + (205 - img.width) // 2, n * 264 + 22))
                    draw.text(
                        (px + 4, n * 264 + 3),
                        f"{ident}  {'foto' if off == 0 else 'telo'}",
                        fill="black",
                    )
    sheet.save(OUT / "review.jpg", quality=90)


if __name__ == "__main__":
    main()
