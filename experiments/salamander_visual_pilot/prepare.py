"""Generate anonymous, balanced open-set visual lineups from experiment 52 calibration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = Path("/data/animal-clef-26-zcu-fav")
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)


def main():
    rng = np.random.default_rng(53)
    meta = pd.read_csv(DATA / "metadata.csv").set_index("image_id")
    pairs = pd.read_csv(OUT.parent / "salamander_gland/pairs.csv").query(
        "role=='cal' and candidate"
    )
    heads = json.loads((ROOT / "outputs/salamander_heads/crops.json").read_text())
    bodies = {
        int(r["image_id"]): r
        for r in json.loads(
            (
                ROOT
                / "outputs/salamander_ablation/processed/c2f9213b56caba0e/records.json"
            ).read_text()
        )
    }
    cases = []
    used_images, used_ids = set(), set()
    for present in rng.permutation([True] * 6 + [False] * 6):
        for top in rng.permutation(pairs.top.unique()):
            identity = meta.at[top, "identity"]
            if identity in used_ids:
                continue
            group = pairs[pairs.top.eq(top)]
            if bool(group.same.any()) != present:
                continue
            pool = group[~group.right.isin(used_images)].sort_values(
                "global", ascending=False, kind="stable"
            )
            wrong = pool[~pool.same].drop_duplicates("right")
            distinct = ~wrong.right.map(meta.identity).duplicated()
            sides = wrong[distinct].right.head(2 if present else 3).tolist()
            if present and pool.same.any():
                sides.append(pool[pool.same].right.iloc[0])
            if len(sides) != 3:
                continue
            rng.shuffle(sides)
            used_images.update(sides)
            used_ids.add(identity)
            matches = [
                letter
                for letter, i in zip("ABC", sides, strict=True)
                if meta.at[i, "identity"] == identity
            ]
            assert len(matches) == int(present)
            cases.append(
                {
                    "top": top,
                    "A": sides[0],
                    "B": sides[1],
                    "C": sides[2],
                    "truth": next(iter(matches), "NONE"),
                }
            )
            break
        else:
            raise RuntimeError("Insufficient independent queries")
    (OUT / "panels").mkdir(exist_ok=True)
    for n, case in enumerate(cases, 1):
        case["case"] = n
        sheet = Image.new("RGB", (1240, 620), "#222222")
        draw = ImageDraw.Draw(sheet)
        for col, (letter, iid) in enumerate(
            (k, case[k]) for k in ("top", "A", "B", "C")
        ):
            ox = (col % 2) * 620
            oy = (col // 2) * 310
            text = f"{n:02}   {'QUERY' if letter == 'top' else letter}"
            draw.text((ox + 12, oy + 3), text, font=FONT)
            with Image.open(DATA / meta.at[iid, "path"]) as source:
                body = source.crop(tuple(bodies[iid]["crop_box"])).convert("RGB")
            rect = heads[str(iid)]["box_in_body"]
            detail = (
                body.crop(rect) if rect[2] > rect[0] and rect[3] > rect[1] else body
            )
            for offset, part, width in ((0, body, 330), (330, detail, 286)):
                if part.height > part.width:
                    part = part.transpose(Image.Transpose.ROTATE_90)
                thumb = ImageOps.contain(
                    part, (width, 265), method=Image.Resampling.LANCZOS
                )
                sheet.paste(
                    thumb,
                    (
                        ox + offset + (width - thumb.width) // 2,
                        oy + 34 + (265 - thumb.height) // 2,
                    ),
                )
        sheet.save(OUT / "panels" / f"case_{n:02}.jpg", quality=94)
    pd.DataFrame(cases).to_csv(OUT / "key.csv", index=False)


if __name__ == "__main__":
    main()
