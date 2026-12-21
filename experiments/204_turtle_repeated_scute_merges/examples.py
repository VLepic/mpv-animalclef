"""Draw the registered head patches for natural matches and a known false alignment."""

from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import torch
from audit import independently_cluster
from geometry import DEST, old
from PIL import Image, ImageDraw, ImageFont
from sklearn.preprocessing import normalize


def choose():
    meta, parents, _ = old.parents_and_rows()
    raw = pd.read_csv(DEST / "external_scutes.csv.gz").query(
        "gate=='geometry' and base==75"
    )
    table = pd.read_csv(DEST / "ablation_group_options.csv.gz")
    worst = (
        table.query("gate=='geometry' and base==75 and panel=='full'")
        .sort_values("false_added", ascending=False)
        .iloc[0]
    )

    def lookup(panel, x, y):
        rows = raw[raw.panel.eq(panel)]
        return rows[
            ((rows.group_x == x) & (rows.group_y == y))
            | ((rows.group_y == x) & (rows.group_x == y))
        ]

    fp = lookup("full", worst.x, worst.y).iloc[0]
    test = table.query(
        "gate=='geometry' and base==75 and panel=='test' and edges>=2 and photo_matching==1"
    ).iloc[0]
    uncertain = lookup("test", test.x, test.y)
    assert len(uncertain) == 2
    with np.load(old.DEST.parent / "60_species_lora/turtle/vectors.npz") as f:
        vec = pd.DataFrame(
            normalize(f["adapted"].astype(np.float32)), index=f["image_id"]
        )
    pos = (
        pd.read_csv(DEST / "independent_period_groups.csv.gz")
        .query("days and panel=='animals_a'")
        .iloc[0]
    )
    ids = parents["animals_a"].index
    local = independently_cluster(ids, meta.date.loc[ids], vec, 0.445)
    w = pd.read_csv(DEST / "witnesses.csv.gz").query("witness and panel=='animals_a'")
    edges = []
    for r in w.itertuples():
        a, b = r.a, r.b
        if local.at[a] == pos.y:
            a, b = b, a
        if local.at[a] == pos.x and local.at[b] == pos.y:
            edges.append((a, b))
    two = next(
        (x, y)
        for x, y in combinations(edges, 2)
        if meta.date.at[x[0]] != meta.date.at[y[0]]
        and meta.date.at[x[1]] != meta.date.at[y[1]]
    )
    out = [(a, b, "A · želva t028 · dvě nezávislá období") for a, b in two]
    out.append((fp.a, fp.b, "Různé želvy · 2 209 chybných vazeb při sloučení"))
    out.extend(
        (r.a, r.b, "Soutěž · tentýž snímek v obou důkazech")
        for r in uncertain.itertuples()
    )
    return out


def render():
    cv2.setNumThreads(1)
    paths = old.crop_sources()
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    rows = choose()
    canvas = Image.new("RGB", (680, 145 * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (a, b, caption) in enumerate(rows):
        a, b = sorted((int(a), int(b)))
        descriptors, images = [], []
        for key in [a, b]:
            with np.load(paths[key] if key in paths else old.crop_path(key)) as src:
                image, mask = src["color"], src["mask"]
            descriptors.append(old.descriptor(image, mask))
            scale = 192 / max(mask.shape)
            shape = tuple(max(1, round(n * scale)) for n in mask.shape[::-1])
            view = cv2.resize(image, shape)
            inside = (
                cv2.resize(mask.astype("uint8"), shape, interpolation=cv2.INTER_NEAREST)
                > 0
            )
            view[~inside] = np.uint8(view[~inside] * 0.3)
            images.append(view)
        (x, d, s), (y, e, t) = descriptors
        k = old.indices(torch.from_numpy(d.astype("f") @ e.astype("f").T)[None])
        overlay = {}
        val = old.correspond(x[k[:, 1]], y[k[:, 2]], s, t, overlay=overlay)
        assert val[5] >= 2 and val[7] > 0
        oy = 145 * i
        draw.text((8, oy + 1), caption, fill="black", font=font)
        for j, (im, key) in enumerate(zip(images, [a, b], strict=True)):
            for name, v in overlay.items():
                for point in v[j]:
                    cv2.circle(
                        im,
                        tuple(np.round(point).astype(int)),
                        3,
                        (0, 244, 253) if name == "anchors" else (255, 100, 30),
                        1,
                        cv2.LINE_AA,
                    )
            im = Image.fromarray(im)
            im.thumbnail((210, 117))
            x0 = 8 + j * 330
            canvas.paste(im, (x0, oy + 24))
            draw.text((x0 + im.width + 6, oy + 25), str(key), fill="#363636", font=font)
    canvas.save(DEST / "priklady.jpg", quality=90)


if __name__ == "__main__":
    render()
