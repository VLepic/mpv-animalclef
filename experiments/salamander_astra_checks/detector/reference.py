"""Recover exp52 targets in pixel coordinates of the unscaled body crop."""

import cv2
import numpy as np
import pandas as pd

from experiments.salamander_gland.check_location import MARKS, RECORDS, REVIEW, TOP


def known_targets():
    rows = []
    keys = pd.read_csv(REVIEW / "key.csv").drop_duplicates("top")
    for case in keys.itertuples():
        x, y, u, v = RECORDS[case.top]["crop_box"]
        nose, neck = np.asarray(TOP[case.case]).reshape(2, 2) * [u - x, v - y]
        dx, dy = nose - neck
        mat = cv2.getAffineTransform(
            np.float32([neck, nose, neck + [-dy, dx]]),
            np.float32([[267, 110], [445, 110], [267, 288]]),
        )
        mx, my, length = MARKS[case.case - 1][0]
        origin_y = 258 * ((case.case - 1) % 4) + 28
        inverse = cv2.invertAffineTransform(mat)
        cx, cy = inverse @ [mx, my - origin_y, 1]
        rows.append(
            (case.top, case.identity, cx, cy, length * np.linalg.norm(inverse[:, 0]))
        )
    return pd.DataFrame(rows, columns=["image_id", "identity", "cx", "cy", "length"])
