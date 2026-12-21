"""Shared local splits and image loading for the AnimalCLEF reproduction."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from baseline.features import read_metadata

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/data/animal-clef-26-zcu-fav")
OUTPUT = ROOT / "experiments/results/08_hsu_full"
ALIGNED = ROOT / "experiments/results/09_hsu_aligned"
LYNX = "LynxID2025"
SALAMANDER = "SalamanderID2025"
TURTLE = "SeaTurtleID2022"
LIZARD = "TexasHornedLizards"
SPECIES = (LYNX, SALAMANDER, TURTLE, LIZARD)
SEED = 2026
HOLDOUT_LIMIT = 384


def splits():
    metadata, sample = read_metadata(DATA)
    archived = pd.read_csv(ROOT / "outputs/baseline/split_manifest.csv", dtype="string")
    metadata["role"] = metadata.image_id.map(archived.set_index("image_id").role)
    views = {}
    for kind in SPECIES:
        subset = metadata.loc[metadata.dataset.eq(kind)]
        partitions = {
            "gallery": subset.loc[subset.role.eq("gallery")],
            "test": subset.loc[subset.split.eq("test")],
        }
        held = subset.loc[subset.role.eq("holdout")]
        if len(held) > HOLDOUT_LIMIT:
            rng = np.random.default_rng(SEED)
            selected = []
            for name in rng.permutation(held.identity.unique()):
                group = held.index[held.identity.eq(name)]
                if len(selected) + len(group) <= HOLDOUT_LIMIT:
                    selected.extend(group)
            held = held.loc[sorted(selected)]
        partitions["holdout"] = held
        views[kind] = {
            split: value.reset_index(drop=True) for split, value in partitions.items()
        }
    return metadata, sample, views


def square(image, size):
    width, height = image.size
    side = max(width, height)
    x, y = (side - width) // 2, (side - height) // 2
    return ImageOps.expand(image, (x, y, side - width - x, side - height - y)).resize(
        (size, size), Image.Resampling.BILINEAR
    )


def load_image(path):
    with Image.open(DATA / path) as image:
        return image.convert("RGB")


def atomic_npz(destination, **arrays):
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(destination)
