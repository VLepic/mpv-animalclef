"""Propose local changes to LAB/Otsu masks and make ID-only review sheets."""

from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from experiments.hsu_reproduction.data import SALAMANDER

HERE = Path(__file__).resolve().parent


def candidate_mask(rgb, original, body):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hue, saturation, value = cv2.split(hsv)
    yellow = body & (hue >= 14) & (hue <= 48) & (saturation >= 62)
    yellow &= (value >= 35) & (lab[..., 2] >= 143)
    candidate = original | yellow
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(candidate.astype("uint8"), cv2.MORPH_CLOSE, kernel) > 0
    return original | (closed & body & (lab[..., 2] >= 136))


def review():
    destination = HERE / "runs" / SALAMANDER
    source = destination / "annotation_inputs"
    output = destination / "mask_review"
    output.mkdir(exist_ok=True)
    rows = pd.read_csv(destination / "splits.csv", dtype={"annotation_id": str})
    for page, group in enumerate(batched(rows.annotation_id, 8), 1):
        sheet = Image.new("RGB", (2 * 392, ((len(group) + 1) // 2) * 410), (23, 23, 23))
        draw = ImageDraw.Draw(sheet)
        for i, ident in enumerate(group):
            rgb = np.asarray(Image.open(source / f"{ident}.png").convert("RGB"))
            original = np.asarray(Image.open(source / f"{ident}_spots.png")) > 0
            body = np.asarray(Image.open(source / f"{ident}_body.png")) > 0
            mask = candidate_mask(rgb, original, body)
            changed = mask & ~original
            Image.fromarray(mask.astype("uint8") * 255).save(
                output / f"{ident}_candidate.png"
            )
            overlay = rgb.copy()
            overlay[changed] = (
                overlay[changed].astype(np.float32) * 0.40
                + np.array([0, 255, 225]) * 0.60
            ).astype("uint8")
            pic = Image.fromarray(overlay)
            pic.save(output / f"{ident}_overlay.png")
            x, y = i % 2 * 392, i // 2 * 410
            sheet.paste(pic, (x, y + 20))
            draw.text(
                (x + 4, y + 2),
                f"#{ident}  +{changed.sum()} pixels in cyan",
                fill="white",
            )
        sheet.save(output / f"review_{page:02d}.png")


if __name__ == "__main__":
    review()
