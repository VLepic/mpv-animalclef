"""Show exact anchor and off-anchor locations on all labelled false matches and test pairs."""

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from registered import (
    DEST,
    WIDTH,
    correspond,
    crop_path,
    crop_sources,
    descriptor,
    indices,
    parents_and_rows,
)


def run():
    cv2.setNumThreads(1)
    meta, _, _ = parents_and_rows()
    paths = crop_sources()
    v = (
        pd.read_csv(DEST / "wider_direct_matches.csv")
        .query("base==75 and method=='geometry'")
        .drop_duplicates(["a", "b"], keep="last")
    )
    pairs = []
    for r in v.itertuples():
        a, b = r.a, r.b
        ta, tb = meta.identity.loc[[a, b]]
        if r.panel == "test" or (pd.notna(ta) and pd.notna(tb)):
            pairs.append(
                (
                    a,
                    b,
                    "soutez" if r.panel == "test" else "ruzne oznacene zelvy",
                    r.scutes,
                )
            )
    canvas = Image.new("RGB", (800, round(np.ceil(len(pairs) / 2)) * 174), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    for pos, (a, b, tag, scutes) in enumerate(pairs):
        loaded = []
        imgs = []
        for k in (a, b):
            with np.load(paths[k] if k in paths else crop_path(k)) as data:
                color, mask = data["color"], data["mask"]
            loaded.append(descriptor(color, mask))
            h, w = color.shape[:2]
            shape = (
                max(1, round(w * WIDTH / max(h, w))),
                max(1, round(h * WIDTH / max(h, w))),
            )
            rgb = cv2.resize(color, shape)
            valid = (
                cv2.resize(mask.astype("uint8"), shape, interpolation=cv2.INTER_NEAREST)
                > 0
            )
            rgb[~valid] = (rgb[~valid] * 0.35).astype("uint8")
            imgs.append(rgb)
        (x, d, s), (y, e, t) = loaded
        k = indices(torch.from_numpy(d.astype("f") @ e.astype("f").T)[None])
        overlay = {}
        out = correspond(x[k[:, 1]], y[k[:, 2]], s, t, overlay=overlay)
        assert out[5] == scutes
        ox = (pos % 2) * 400
        oy = (pos // 2) * 174
        draw.text(
            (ox + 4, oy + 1), f"{a} / {b}  {tag}  ({int(scutes)} plosek)", fill="black"
        )
        for i, img in enumerate(imgs):
            for k, points in overlay.items():
                for point in points[i]:
                    xy = tuple(np.round(point).astype(int))
                    col = (1, 239, 255) if k == "anchors" else (255, 83, 27)
                    cv2.circle(img, xy, 3, col, 1, lineType=cv2.LINE_AA)
            im = Image.fromarray(img)
            im.thumbnail((192, 150))
            canvas.paste(im, (ox + i * 196 + 2, oy + 19))
    canvas.save(DEST / "vizualni_kontrola.jpg", quality=90)


if __name__ == "__main__":
    run()
