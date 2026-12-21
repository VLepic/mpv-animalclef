"""Show head and shoulder at matched scale using manually placed snout and neck points."""

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.salamander_crossview_miew.train import rows_for_run
from experiments.salamander_crossview_review.prepare import FONT, OUT, photo

# Coordinates in each displayed source crop, from snout to neck, in fractions of width/height.
TOP = {
    1: (0.72, 0.00, 0.71, 0.16),
    2: (0.42, 0.00, 0.44, 0.15),
    3: (0.48, 0.00, 0.47, 0.16),
    4: (0.43, 0.00, 0.39, 0.20),
    5: (0.47, 0.00, 0.48, 0.16),
    6: (0.98, 0.20, 0.48, 0.39),
    7: (0.42, 0.00, 0.44, 0.15),
    8: (0.64, 0.02, 0.65, 0.25),
    9: (0.51, 0.00, 0.51, 0.16),
    10: (0.59, 0.00, 0.60, 0.17),
    11: (0.45, 0.00, 0.43, 0.14),
    12: (0.52, 0.99, 0.56, 0.83),
    13: (0.43, 0.00, 0.39, 0.20),
    14: (0.53, 0.00, 0.53, 0.22),
    15: (0.64, 0.02, 0.65, 0.25),
    16: (0.42, 0.00, 0.44, 0.15),
    17: (0.43, 0.00, 0.39, 0.20),
    18: (0.47, 0.00, 0.48, 0.16),
    19: (0.29, 0.99, 0.44, 0.81),
}
# Most right-view photographs show the snout downwards.
SIDE = {
    1: ((0.72, 0.99, 0.67, 0.57), (0.995, 0.55, 0.57, 0.55)),
    2: ((0.77, 0.99, 0.58, 0.56), (0.60, 0.99, 0.55, 0.55)),
    3: ((0.70, 0.99, 0.62, 0.56), (0.71, 0.99, 0.62, 0.56)),
    4: ((0.75, 0.99, 0.71, 0.52), (0.99, 0.60, 0.47, 0.56)),
    5: ((0.81, 0.99, 0.71, 0.59), (0.61, 0.99, 0.60, 0.60)),
    6: ((0.99, 0.39, 0.45, 0.40), (0.99, 0.47, 0.54, 0.47)),
    7: ((0.99, 0.26, 0.48, 0.48), (0.60, 0.99, 0.55, 0.55)),
    8: ((0.65, 0.99, 0.64, 0.56), (0.63, 0.99, 0.62, 0.55)),
    9: ((0.82, 0.99, 0.68, 0.55), (0.70, 0.99, 0.62, 0.56)),
    10: ((0.81, 0.99, 0.67, 0.55), (0.77, 0.99, 0.58, 0.56)),
    11: ((0.66, 0.99, 0.66, 0.54), (0.76, 0.99, 0.55, 0.54)),
    12: ((0.39, 0.00, 0.45, 0.44), (0.78, 0.99, 0.67, 0.55)),
    13: ((0.75, 0.99, 0.71, 0.52), (0.79, 0.99, 0.78, 0.50)),
    14: ((0.57, 0.99, 0.59, 0.53), (0.55, 0.99, 0.50, 0.53)),
    15: ((0.65, 0.99, 0.64, 0.56), (0.67, 0.99, 0.64, 0.53)),
    16: ((0.60, 0.99, 0.55, 0.55), (0.76, 0.99, 0.55, 0.54)),
    17: ((0.75, 0.99, 0.71, 0.52), (0.76, 0.99, 0.75, 0.49)),
    18: ((0.81, 0.99, 0.71, 0.59), (0.56, 0.99, 0.50, 0.55)),
    19: ((0.30, 0.00, 0.40, 0.42), (0.68, 0.99, 0.62, 0.52)),
}


def detail(im, points):
    nose, neck = np.array(points).reshape(2, 2) * im.size
    dx, dy = nose - neck
    src = np.float32([neck, nose, neck + [-dy, dx]])
    dst = np.float32([[267, 110], [445, 110], [267, 288]])
    return Image.fromarray(
        cv2.warpAffine(
            np.asarray(im),
            cv2.getAffineTransform(src, dst),
            (490, 230),
            borderValue=(24, 24, 24),
        )
    )


def main():
    g = rows_for_run().set_index("image_id")
    cases = pd.read_csv(OUT / "key.csv", usecols=["case", "top", "A", "B"])
    for start in range(0, len(cases), 4):
        subset = cases.iloc[start : start + 4]
        board = Image.new("RGB", (490 * 3, 258 * len(subset)), "#181818")
        draw = ImageDraw.Draw(board)
        for j, row in enumerate(subset.itertuples()):
            for k, (idx, points) in enumerate(
                zip(
                    (row.top, row.A, row.B),
                    (TOP[row.case], *SIDE[row.case]),
                    strict=True,
                )
            ):
                draw.text(
                    (k * 490 + 10, j * 258 + 2),
                    f"{row.case:02}   {('shora', 'A', 'B')[k]}",
                    font=FONT,
                )
                board.paste(detail(photo(idx, g), points), (k * 490, j * 258 + 28))
        board.save(OUT / f"detail_{start // 4 + 1}.jpg", quality=95)


if __name__ == "__main__":
    main()
