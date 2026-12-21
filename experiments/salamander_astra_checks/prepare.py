"""Make blinded verification panels from frozen local scores and predicted clusters."""

import argparse
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import DATA
from experiments.salamander_gland.local import HEAD, RECORDS
from experiments.salamander_gland.local import OUT as GLAND
from experiments.salamander_gland.run import SPEC

OUT = Path(__file__).resolve().parent
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)


def proposals():
    pairs = pd.read_csv(GLAND / "pairs.csv")
    hold = pd.read_csv(GLAND / "clusters.csv")
    fit = pairs.query("role=='fit' and candidate and inliers>0")
    cols = SPEC["gland"]
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)
    ).fit(fit[cols], fit.same)
    ev = pairs.query("role=='eval' and candidate and inliers>0").copy()
    base = hold.base.to_numpy()
    ev = ev[base[ev.i] != base[ev.j]].copy()
    ev["score"] = model.predict_proba(ev[cols])[:, 1]
    empty = set(hold.image_id) - set(
        pairs.query("role=='eval' and same").loc[
            lambda f: base[f.i] != base[f.j], "top"
        ]
    )
    ranked = (
        ev.sort_values("score", ascending=False, kind="stable")
        .drop_duplicates("top")
        .head(30)
        .copy()
    )
    ref = pd.read_csv(GLAND / "top_five.csv").query("method=='gland'")
    assert (
        ranked.head(5).top.tolist() == ref.top.tolist()
        and ranked.head(5).right.tolist() == ref.right.tolist()
    )
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["case"] = np.random.default_rng(54).permutation(len(ranked)) + 1
    ranked["empty"] = ranked.top.isin(empty)
    return ranked, hold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--updated", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    output = OUT / "updated" if args.updated else OUT
    if args.test:
        output = OUT / "test"
    output.mkdir(exist_ok=True)
    ranked, hold = proposals()
    with (GLAND / "features.pkl").open("rb") as f:
        feats = pickle.load(f)
    meta = pd.read_csv(DATA / "metadata.csv").set_index("image_id")
    base = hold.set_index("image_id").base

    if args.test:
        from experiments.salamander_astra_checks.detector.detector import locate
        from experiments.salamander_crossview_miew.train import PREV

        ranked = pd.read_csv(OUT / "test_review_queue.csv")
        ranked["rank"] = np.arange(1, len(ranked) + 1)
        ranked["case"] = np.random.default_rng(542).permutation(len(ranked)) + 1
        split = (
            pd.read_csv(PREV / "split.csv")
            .query("role=='test'")
            .sort_values("source_sha256")
        )
        base = (
            pd.read_csv(PREV / "submission_unordered_spots.csv")
            .set_index("image_id")
            .cluster.loc[split.image_id]
        )
        ranked["i"] = base.index.get_indexer(ranked.top)
        ranked["j"] = base.index.get_indexer(ranked.right)
        ranked["same"] = None
        ranked["empty"] = None
        relevant = base.isin(base.loc[np.r_[ranked.top, ranked.right]])
        for i in base.index[relevant]:
            feats[i] = locate(i, meta.at[i, "orientation"])
    elif args.updated:
        from experiments.salamander_astra_checks.detector.detector import locate

        ranked = pd.read_csv(OUT / "top5_updated.csv")
        ranked["rank"] = np.arange(1, len(ranked) + 1)
        ranked["case"] = np.random.default_rng(541).permutation(len(ranked)) + 1
        ix = pd.Index(hold.image_id)
        ranked["i"] = ix.get_indexer(ranked.top)
        ranked["j"] = ix.get_indexer(ranked.right)
        assert min(ranked.i) >= 0 and min(ranked.j) >= 0
        candidates = pd.read_csv(GLAND / "pairs.csv").query("role=='eval' and same")
        roots = hold.base.to_numpy()
        ranked["empty"] = ~ranked.top.isin(
            candidates.loc[roots[candidates.i] != roots[candidates.j], "top"]
        )
        relevant = base.isin(base.loc[np.r_[ranked.top, ranked.right]])
        for i in base.index[relevant]:
            if meta.at[i, "orientation"] == "top":
                feats[i] = locate(i)

    def quality(i):
        g = feats.get(i)
        return (
            -1.0
            if g is None
            else np.log1p(min(g["span"])) + np.log1p(min(30, len(g["dots"])))
        )

    def extra(i):
        others = base.index[(base == base.at[i]) & (base.index != i)]
        return max(others, key=quality) if len(others) else None

    @lru_cache(maxsize=80)
    def tiles(i):
        with Image.open(DATA / meta.at[i, "path"]) as im:
            body = im.crop(RECORDS[i]["crop_box"]).convert("RGB")
        box = HEAD[str(i)]["box_in_body"]
        head = body.crop(box) if box[2] > box[0] and box[3] > box[1] else body
        g = feats.get(i)
        detail = head
        if g is not None:
            x, y = g["center"]
            r = max(12, max(g["span"]) * 1.35)
            detail = body.crop(
                (
                    max(0, int(x - r)),
                    max(0, int(y - r)),
                    min(body.width, int(x + r + 1)),
                    min(body.height, int(y + r + 1)),
                )
            )
        out = []
        for img, w in zip((body, head, detail), (285, 260, 235), strict=True):
            if img.height > img.width:
                img = img.transpose(Image.Transpose.ROTATE_90)
            out.append(ImageOps.contain(img, (w - 5, 166)))
        return out

    samples = []
    folder = output / ("context" if args.context else "pairs")
    folder.mkdir(exist_ok=True)
    for row in ranked.itertuples():
        a, b = int(row.top), int(row.right)
        extras = [extra(a), extra(b)]
        samples.append(
            {
                "case": row.case,
                "rank": row.rank,
                "top": a,
                "right": b,
                "i": row.i,
                "j": row.j,
                "score": row.score,
                "same": row.same,
                "empty": row.empty,
                "extra_a": extras[0],
                "extra_b": extras[1],
            }
        )
        photos = [("A", a), ("B", b)]
        if args.context:
            photos.extend(
                [
                    (tag, i)
                    for tag, i in zip(("A2", "B2"), extras, strict=True)
                    if i is not None
                ]
            )
        sheet = Image.new("RGB", (800, 195 * len(photos)), (32, 32, 32))
        draw = ImageDraw.Draw(sheet)
        for j, (tag, i) in enumerate(photos):
            y = j * 195
            draw.text((12, y + 1), f"{row.case:02}   {tag}", font=FONT, fill="white")
            for tile, left, w in zip(
                tiles(i), (0, 285, 545), (285, 260, 235), strict=True
            ):
                sheet.paste(
                    tile,
                    (left + (w - tile.width) // 2, y + 27 + (166 - tile.height) // 2),
                )
        sheet.save(folder / f"{row.case:02}.jpg", quality=94)
    pd.DataFrame(samples).to_csv(output / "proposals.csv", index=False)


if __name__ == "__main__":
    main()
