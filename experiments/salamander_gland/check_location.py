"""Post-hoc localization check on distinct photographs from the existing visual review."""

import pickle

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.post40.salamanders import RECORDS
from experiments.salamander_crossview_review.details import SIDE, TOP
from experiments.salamander_crossview_review.prepare import OUT as REVIEW
from experiments.salamander_gland.local import OUT

# Approximate target center and length (pixels in the original review contact sheet).
# A hit means center error <= one quarter of the marked gland length.
MARKS = [
    [(262, 186, 95), (794, 132, 88), (1332, 124, 71)],
    [(311, 439, 91), (831, 401, 74), (1330, 399, 63)],
    [(331, 698, 84), (817, 634, 73), (1349, 646, 67)],
    [(313, 950, 97), (835, 924, 58), (1314, 927, 87)],
    [(321, 217, 72), (792, 142, 69), (1305, 123, 68)],
    [(320, 397, 77), (781, 355, 77), (1318, 394, 73)],
    [(311, 697, 91), (847, 647, 68), (1330, 655, 63)],
    [(344, 975, 76), (796, 919, 81), (1317, 891, 85)],
    [(301, 210, 90), (829, 153, 73), (1312, 110, 72)],
    [(302, 461, 78), (811, 408, 69), (1322, 405, 72)],
    [(321, 732, 88), (822, 656, 70), (1287, 668, 88)],
    [(309, 981, 111), (837, 877, 104), (1296, 902, 69)],
    [(313, 173, 97), (835, 149, 58), (1319, 166, 88)],
    [(340, 459, 73), (814, 412, 65), (1301, 419, 73)],
    [(344, 717, 76), (796, 661, 81), (1301, 665, 83)],
    [(311, 955, 91), (842, 919, 60), (1287, 923, 88)],
    [(313, 173, 97), (835, 149, 58), (1297, 141, 97)],
    [(321, 475, 72), (792, 400, 69), (1307, 404, 76)],
    [(316, 710, 67), (816, 671, 65), (1338, 657, 62)],
]


def main():
    with (OUT / "features.pkl").open("rb") as f:
        feats = pickle.load(f)
    key = pd.read_csv(REVIEW / "key.csv")
    records = {}
    board = Image.new("RGB", (3 * 245, 19 * 115))
    for case in key.itertuples():
        n = case.case - 1
        sheet = Image.open(REVIEW / f"detail_{n // 4 + 1}.jpg")
        for col, (iid, bounds, mark) in enumerate(
            zip(
                (case.top, case.A, case.B),
                (TOP[case.case], *SIDE[case.case]),
                MARKS[n],
                strict=True,
            )
        ):
            x, y, u, v = RECORDS[iid]["crop_box"]
            nose, neck = np.array(bounds).reshape(2, 2) * [u - x, v - y]
            dx, dy = nose - neck
            mat = cv2.getAffineTransform(
                np.float32([neck, nose, neck + [-dy, dx]]),
                np.float32([[267, 110], [445, 110], [267, 288]]),
            )
            origin = np.array([490 * col, 258 * (n % 4) + 28])
            target = np.array(mark[:2]) - origin
            tile = sheet.crop((*origin, *(origin + [490, 230])))
            draw = ImageDraw.Draw(tile)
            r = mark[2] / 4
            draw.ellipse(
                (*list(target - r), *list(target + r)), outline="lime", width=3
            )
            hit = False
            error = None
            if feats[iid] is not None:
                pred = mat @ np.r_[feats[iid]["center"], 1]
                error = float(np.linalg.norm(target - pred) / mark[2])
                hit = error <= 0.25
                draw.line([tuple(pred - 7), tuple(pred + 7)], fill="red", width=4)
                draw.line(
                    [tuple(pred + [-7, 7]), tuple(pred + [7, -7])], fill="red", width=4
                )
            if iid not in records:
                records[iid] = {
                    "image_id": iid,
                    "view": "top" if col == 0 else "right",
                    "error_lengths": error,
                    "hit": hit,
                }
            board.paste(tile.resize((245, 115)), (col * 245, n * 115))
    df = pd.DataFrame(records.values())
    df.to_csv(OUT / "location.csv", index=False)
    board.save(OUT / "location.jpg", quality=88)
    print(df.groupby("view").hit.agg(["sum", "count"]))


if __name__ == "__main__":
    main()
