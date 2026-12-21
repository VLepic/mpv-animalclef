"""Recluster development queries while keeping gallery references out of every query stage."""
import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import atomic_npz, LYNX, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import lynx_masked_partition as masked
from experiments import lynx_shadow_parent as original
from experiments.graphs import OUT
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_geometry_transfer import planned
from experiments.lynx_flank_tokens import DEST as VOTES

DEST = OUT / '156_lynx_group_gallery'
DEVELOPMENT = OUT / '87_lynx_merge_compatibility'


def subsets():
    rows = pd.read_csv(DEVELOPMENT / 'dev_photos.csv', dtype={'image_id': str})
    rng = np.random.default_rng(156)
    folds = np.empty(len(rows), dtype=int)
    for indices in rows.groupby('identity').indices.values():
        shift = rng.integers(4)
        folds[rng.permutation(indices)] = (shift + np.arange(len(indices))) % 4
    rows['reference_fold'] = folds
    rows.to_csv(DEST / 'episodes.csv', index=False)
    return rows, {f'{role}_{fold}': rows[(rows.development_set == role) & (folds != fold)].reset_index(drop=True)
                  for role in ('train', 'cal') for fold in range(4)}


def adapted(base, ids, vectors, models):
    pairs, valid = masked.make_pairs(base, ids, vectors)
    probability = models['whole'].predict_proba(pairs[masked.columns('whole')])[:, 1]
    probability[valid] = models['adapted'].predict_proba(pairs.loc[valid, masked.columns('adapted')])[:, 1]
    return fcluster(linkage(1-probability, method='average'), .7, criterion='distance')


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(37)
    rows, panels = subsets()
    ix = pd.Index(rows.image_id)
    _, _, views = splits()
    gallery = views[LYNX]['gallery']
    calibration = fit_calibrations(LYNX, gallery, LocalEvidence(LYNX, 'gallery', calibration_rows(gallery), 512))
    counts = [LocalEvidence(LYNX, 'mixed', rows, 512, flip=flip, destination=DEVELOPMENT) for flip in (False, True)]
    for pool in counts:
        pool.path = DEST / 'counts' / pool.path.name
        if pool.path.exists():
            with np.load(pool.path) as data:
                pool.cache[:] = data['counts']
    embeddings = {}
    for kind in ('dino', 'miew_ft'):
        with np.load(DEVELOPMENT / 'embeddings' / LYNX / f'mixed_{kind}.npz') as data:
            assert data['image_ids'].tolist() == ix.tolist()
            embeddings[kind] = data['vectors']
    banks = Banks()
    voters = joblib.load(VOTES / 'calibrated_models.joblib')
    models = joblib.load(masked.DEST / 'pair_models.joblib')
    with np.load(masked.DEST / 'vectors.npz') as data:
        vectors = dict(data)
    vector_ids = pd.Index(vectors.pop('ids'))
    with np.load(DEVELOPMENT / 'hardnet_body.npz') as hardnet:
        for role, frame in panels.items():
            dest = DEST / f'{role}_parents.csv'
            if dest.exists():
                existing = pd.read_csv(dest, dtype={'image_id': str})
                assert existing.image_id.tolist() == frame.image_id.tolist()
                continue
            pos = ix.get_indexer(frame.image_id)
            assert min(pos) >= 0
            for kind, bank in embeddings.items():
                atomic_npz(DEST / 'embeddings' / LYNX / f'{role}_{kind}.npz',
                           image_ids=frame.image_id.to_numpy(dtype=str), vectors=bank[pos])
            local, mirror = [original.Subset(pool, pos) for pool in counts]
            stage = original.partitions(role, frame, local, mirror, calibration, DEST)
            stage['geometry'] = original.final_stage(role, frame, stage['F'], local, hardnet, DEST)
            table = pd.DataFrame(stage, index=pd.Index(frame.image_id.astype(int), name='image_id'))
            table['parent84'] = planned(table.geometry.astype(str), banks, voters)
            table['parent135'] = adapted(table.parent84, vector_ids, vectors, models)
            table.to_csv(dest)
            print(role, len(table), table.parent135.nunique(), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3, user_api='blas'):
        main()
