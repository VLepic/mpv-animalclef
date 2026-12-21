"""Rebuild the competition HSU stages on full-size labelled salamander panels."""
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction import regions
from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.features import MIEW_SIZE, Miew, embed
from experiments.hsu_reproduction.local import LocalEvidence
from experiments.hsu_reproduction.refine import stage_c_salamander
from experiments.hsu_reproduction.run import get_models, route
from experiments.hsu_reproduction.stage_a import cosine, embeddings, stage_a
from experiments.graphs import META, OUT
from experiments.salamander_expanded_density import bank

DEST = OUT/'142_salamander_full_parent'
SOURCE = OUT/'109_salamander_density_transfer'
REFERENCE = OUTPUT/'combined_k80_p512'/'partitions'


def disagreements(left, right):
    left, right = np.asarray(left), np.asarray(right)
    assert len(left) == len(right)
    return int(np.count_nonzero((left[:, None] == left) ^ (right[:, None] == right)) // 2)


class PanelEvidence:
    def __init__(self, evidence, positions):
        self.shared = evidence
        self.positions = positions

    def counts(self, pairs):
        return self.shared.counts(self.positions[pairs])


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    views = splits()[2][SALAMANDER]
    args = SimpleNamespace(points=512, shortlist=80, variant='combined')
    calibrators, classifier = get_models(SALAMANDER, views['gallery'], args)
    checks = []
    for role in ('holdout', 'test'):
        frame = views[role]
        local = LocalEvidence(SALAMANDER, role, frame, 512)
        with np.load(REFERENCE/f'{SALAMANDER}_{role}.npz') as saved:
            assert list(saved['image_ids']) == list(frame.image_id)
            output = route(SALAMANDER, role, frame, local, calibrators, classifier, args)
            for name in ('A_HDBSCAN','A','C','F'):
                checks.append(dict(role=role, stage=name, different=disagreements(saved[name], output[name])))
        print(role, checks[-4:], flush=True)
    pd.DataFrame(checks).to_csv(DEST/'hsu_controls.csv', index=False)
    assert all(c['different'] == 0 for c in checks), checks
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    models, shared = bank(rows)
    shared.path = DEST/'counts.npz'
    if shared.path.exists():
        with np.load(shared.path) as cached:
            shared.cache = cached['counts']
    panels = pd.read_csv(SOURCE/'panels.csv')
    for role, panel in panels.groupby('panel'):
        index = pd.Index(panel.image_id, name='image_id').sort_values()
        frame = rows.loc[index].reset_index()
        frame.image_id = frame.image_id.astype(str)
        pos = rows.index.get_indexer(index)
        local = PanelEvidence(shared, pos)
        for name, model in models.items():
            assert list(model['image_ids'][pos]) == list(frame.image_id)
            atomic_npz(DEST/'embeddings'/SALAMANDER/f'{role}_{name}.npz',
                       image_ids=model['image_ids'][pos], vectors=model['vectors'][pos])
        initial, a, _ = stage_a(SALAMANDER, role, frame, local, calibrators, 80, reciprocal_weight=.25,
                                primary_root=DEST, feature_root=DEST)
        before = pd.read_csv(SOURCE/f'{role}_densities.csv').set_index('image_id').before.loc[index]
        difference = disagreements(initial, before)
        checks.append(dict(role=role, stage='A_HDBSCAN', different=difference))
        assert not difference, (role, difference)
        embed('miew', Miew().cuda().eval(), frame, SALAMANDER, role, MIEW_SIZE, destination=DEST)
        raw = embeddings(SALAMANDER, role, 'miew', frame, destination=DEST)
        c = stage_c_salamander(frame, a, raw, local)
        with patch.object(regions, 'OUTPUT', DEST):
            descriptors = regions.region_features(frame, role)
        f = regions.stage_e(frame, c, cosine(raw), descriptors, classifier)
        pd.DataFrame(dict(A_HDBSCAN=initial,A=a,C=c,F=f),index=index).to_csv(DEST/f'{role}_hsu.csv')
        atomic_npz(shared.path, counts=shared.cache)
        print(role, len(np.unique(a)), len(np.unique(c)), len(np.unique(f)), flush=True)
    pd.DataFrame(checks).to_csv(DEST/'hsu_controls.csv', index=False)


if __name__ == '__main__':
    main()
