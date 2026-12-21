"""Render original photographs with coordinate rulers, independent of predictions."""

import argparse

import cv2
import numpy as np
import pandas as pd

from experiments.hsu_reproduction.data import DATA
from experiments.post40.salamanders import RECORDS

from .sample import OUT

TILE_W, TILE_H = 200, 240
ZOOM = 5.0
W, H, BORDER = 400, 340, 30


def photo(row):
    x, y, u, v = RECORDS[row.image_id]["crop_box"]
    return cv2.imread(str(DATA / row.path))[y:v, x:u]


def transform(image, focus=None):
    h, w = image.shape[:2]
    s = min(198 / w, 216 / h)
    shift = np.array([(TILE_W - s * w) / 2, 22 + (216 - s * h) / 2])
    if focus is not None:
        shift = (shift - focus) * ZOOM + [W / 2, H / 2]
        s *= ZOOM
    return np.column_stack([s * np.eye(2), shift])


def label(im, string, pos):
    cv2.putText(
        im,
        str(string),
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def sheet(zoom):
    sample = pd.read_csv(OUT / "sample.csv")
    focus = pd.read_csv(OUT / "focus.csv").set_index("image_id") if zoom else None
    cells = []
    for row in sample.itertuples():
        im = photo(row)
        point = focus.loc[row.image_id, ["x", "y"]].to_numpy() if zoom else None
        size = (W, H) if zoom else (TILE_W, TILE_H)
        tile = cv2.warpAffine(im, transform(im, point), size)
        if zoom:
            tile = cv2.copyMakeBorder(
                tile, BORDER, 0, BORDER, 0, cv2.BORDER_CONSTANT, value=(36, 36, 36)
            )
            for x in range(0, W, 25):
                cv2.line(
                    tile,
                    (BORDER + x, BORDER - 5),
                    (BORDER + x, BORDER),
                    (255, 255, 255),
                    1,
                )
                if x % 50 == 0:
                    label(tile, x, (BORDER + x - 2, BORDER - 8))
            for y in range(50, H, 50):
                label(tile, y, (1, BORDER + y + 4))
                cv2.line(
                    tile,
                    (BORDER - 4, BORDER + y),
                    (BORDER, BORDER + y),
                    (255, 255, 255),
                    1,
                )
        label(tile, row.image_id, (3, 14))
        cells.append(tile)
    if zoom:
        for i in range(0, len(cells), 4):
            cv2.imwrite(
                str(OUT / f"blind_{i // 4 + 1}.jpg"),
                np.vstack(
                    [np.hstack(cells[i : i + 2]), np.hstack(cells[i + 2 : i + 4])]
                ),
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            )
    else:
        cv2.imwrite(
            str(OUT / "overview.jpg"),
            np.vstack([np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoom", action="store_true")
    sheet(parser.parse_args().zoom)
