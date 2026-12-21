"""Recompute the five banks with every available labelled photograph outside each panel."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.data import SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_reference_overlap as overlap
from experiments.graphs import META
from experiments.salamander_expanded_density import bank
from experiments.salamander_full_parent import DEST, SOURCE


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    train = rows[rows.split.eq('train')]
    models, shared = bank(rows)
    shared.path = DEST/'counts.npz'
    with np.load(shared.path) as cached:
        shared.cache = cached['counts']
    gallery = splits()[2][SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    log = []
    with TemporaryDirectory() as work, patch.object(overlap,'DEST',DEST):
        for role in ('new0','new1'):
            before = pd.read_csv(SOURCE/f'{role}_densities.csv').set_index('image_id').before.astype(str)
            available = train[~train.index.isin(before.index)]
            _,sources = overlap.compute(role,'mixed',before.index,before,available,rows,models,shared,cal,Path(work))
            log.extend(sources)
            atomic_npz(shared.path,counts=shared.cache)
            print(role,len(available),'reference photos',flush=True)
    pd.concat(log,ignore_index=True).to_csv(DEST/'mixed_references.csv.gz',index=False)


if __name__ == '__main__':
    main()
