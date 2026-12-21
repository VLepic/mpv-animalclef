"""Match the three actual competition cuts to labelled natural and constructed examples."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from evaluate import photos
from PIL import Image, ImageDraw
from study import DEST, head, local, transfer

FULL = ["2019_20", "2021_22", "sparse", "bouts", "full", "animals_a", "animals_b"]


def run():
    meta, _, _ = local.parents_and_rows()
    banks = [head.inputs()[2], transfer.banks()[2]]
    p = pd.read_csv(
        DEST / "candidate_cuts.csv.gz", dtype={"group": str, "base": str}
    ).query("method=='head_body' and (base=='75' or base=='local')")
    g = pd.read_csv(DEST / "geometry.csv.gz")
    edges = {
        tuple(v)
        for v in g.query("anchors>=4 and scutes>=2 and advantage>0")[
            ["a", "b"]
        ].to_numpy()
    }
    rows = []
    for r in p.itertuples():
        x, y = photos(r.left), photos(r.right)
        side = banks[int(r.panel in ("animals_a", "animals_b", "mixed_a", "mixed_b"))]
        ax = side.loc[x, ["left", "right"]].max().to_numpy()
        ay = side.loc[y, ["left", "right"]].max().to_numpy()
        view = np.minimum(ax, ay).max()
        square = lambda z: len(set(combinations(sorted(z), 2)) & edges)
        inside = sorted((square(x), square(y)))
        gx = len({tuple(sorted(v)) for v in product(x, y)} & edges)
        days = len(set(meta.date.loc[x + y]))
        label = (
            "test"
            if r.panel == "test"
            else (
                "held"
                if r.panel in FULL
                else ("cal" if r.panel == "cal" else "mixture")
            )
        )
        rows.append(
            {
                "panel": r.panel,
                "scope": label,
                "base": r.base,
                "group": r.group,
                "kind": r.kind,
                "sides": " | ".join(sorted((r.left, r.right))),
                "cut_shape": r.cut_shape,
                "one_day": days == 1,
                "lateral_agrees": view >= 0.65,
                "common_lateral": view,
                "internal_both": inside[0] > 0,
                "geom_min": inside[0],
                "geom_max": inside[1],
                "bridge": gx,
                "known": r.known,
                "removed": r.removed,
                "correct": r.correct,
                "harmed": r.harmed,
                "exact": r.exact,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / "head_body_contexts.csv.gz", index=False)
    context = []
    for r in frame[frame.scope == "test"].itertuples():
        for scope in ["cal", "held", "mixture"]:
            for source in ["natural", "local"]:
                sample = frame[
                    (frame.scope == scope)
                    & ((frame.base == "local") == (source == "local"))
                    & (frame.known == frame.removed)
                ]
                sample = sample.drop_duplicates("sides")
                for level, match in [
                    ("shape", sample.cut_shape == r.cut_shape),
                    (
                        "shape_day_view",
                        (sample.cut_shape == r.cut_shape)
                        & (sample.one_day == r.one_day)
                        & (sample.lateral_agrees == r.lateral_agrees),
                    ),
                    (
                        "plus_scutes",
                        (sample.cut_shape == r.cut_shape)
                        & (sample.one_day == r.one_day)
                        & (sample.lateral_agrees == r.lateral_agrees)
                        & (sample.internal_both == r.internal_both)
                        & ((sample.bridge > 0) == (r.bridge > 0)),
                    ),
                ]:
                    selected = sample[match]
                    context.append(
                        {
                            "test_group": r.group,
                            "scope": scope,
                            "source": source,
                            "level": level,
                            "distinct_cuts": len(selected),
                            "exact": selected.exact.sum(),
                            "correct": selected.correct.sum(),
                            "harmed": selected.harmed.sum(),
                            "harmed_cuts": (selected.harmed > 0).sum(),
                        }
                    )
    pd.DataFrame(context).to_csv(DEST / "competition_analogues.csv", index=False)
    art = p[(p.panel == "test") & (p.base == "75")]
    paths = local.crop_sources()
    canvas = Image.new("RGB", (960, len(art) * 148), "white")
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(art.itertuples()):
        x, y = photos(r.left), photos(r.right)
        top = i * 148
        draw.text(
            (3, top),
            f"Skupina {r.group.rsplit('_', 1)[-1]}   {meta.date.at[x[0]]}   |   navrzeny rez {len(x)} + {len(y)}",
            fill="black",
        )
        for j, k in enumerate(x + y):
            with np.load(paths[k] if k in paths else local.crop_path(k)) as data:
                img = Image.fromarray(data["color"])
                img.thumbnail((167, 100))
            left = j * 176 + (20 if j >= len(x) else 0)
            canvas.paste(img, (left + 2, top + 18))
            lr = banks[0].loc[k, ["left", "right"]]
            legend = f"{k}  L {lr.left:.2f}  P {lr.right:.2f}"
            draw.text((left + 2, top + 122), legend, fill="black")
        sep = len(x) * 176 + 6
        draw.line((sep, top + 16, sep, top + 136), fill="#b34732", width=3)
    canvas.save(DEST / "soutezni_rezy.jpg", quality=90)


if __name__ == "__main__":
    run()
