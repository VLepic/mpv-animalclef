"""Reproduce the two competition matchers on independent, labelled recaptures."""
import argparse
import hashlib

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_lizard_matching import CONFIDENCE, COUNT_CONFIDENCE, score
from experiments.lizard_recapture_data import CACHE, DEST


def load_image(key):
    image = cv2.imread(str(CACHE / (key + '.png')), cv2.IMREAD_COLOR)
    if image is None or image.shape != (512, 512, 3):
        raise ValueError(f'Invalid preprocessed image {key}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(role):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    photos = pd.read_csv(DEST / 'photos.csv')
    keys = photos.loc[photos.role.eq(role), 'image_id'].tolist()
    signature = hashlib.sha256()
    for key in keys:
        signature.update((CACHE / (key + '.png')).read_bytes())
    destination = DEST / role
    destination.mkdir(exist_ok=True)
    indices = np.column_stack(np.triu_indices(len(keys), 1))
    checks = [(keys[a], keys[b]) for a, b in [(0, 1), (12, 144), (83, 171)]]
    for matcher in ('aliked', 'sift'):
        score(keys, indices, signature.hexdigest(), matcher, destination=destination,
              image_loader=load_image, check_pairs=checks,
              decision_thresholds=((COUNT_CONFIDENCE, False), (CONFIDENCE, True)))
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['cal', 'holdout'])
    main(parser.parse_args().role)
