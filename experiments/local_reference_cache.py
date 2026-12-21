"""Complete the missing train-train spot matches for unbiased reference episodes."""
import json
import numpy as np
import pandas as pd

from experiments.graphs import ROOT, OUT
from salamander.local import pairwise_scores

DEST = OUT/'65_local_reference'
SOURCE = ROOT/'outputs/salamander_ablation'


def build():
    rows = pd.read_csv(SOURCE/'input_rows.csv')
    root, = (SOURCE/'local_features').glob('D_spots_local-*')
    manifest = json.loads((root/'manifest.json').read_text())
    assert rows.image_id.astype(str).to_list()==manifest['config']['image_ids']
    arrays = {k:np.load(root/f'{k}.npy',mmap_mode='r') for k in ('keypoints','counts','sizes','descriptors')}
    original = np.load(next((SOURCE/'pair_scores').glob('D_spots*/scores.npy')))
    test = np.load(next((SOURCE/'competition_inference/pair_scores').glob('D_spots*/scores.npy')))
    combined = np.where(np.isfinite(original), original, test)
    train = rows.index[rows.split.eq('train')].to_numpy()
    a,b = np.triu_indices(len(train),1)
    a,b = train[a],train[b]
    missing = ~np.isfinite(combined[a,b])
    pairs = np.column_stack((a[missing],b[missing])).astype('i')
    if len(pairs):
        supplemental, _ = pairwise_scores(rows,pairs,arrays,manifest,DEST,'train_extra',batch_size=32)
        i,j = pairs.T
        combined[i,j] = combined[j,i] = supplemental[i,j]
    assert np.isfinite(combined).all() and np.array_equal(combined,combined.T)
    temporary = DEST/'scores.partial.npz'
    np.savez(temporary,image_id=rows.image_id.to_numpy(),spots=combined.astype(np.uint16))
    temporary.replace(DEST/'scores.npz')
    print('complete',len(rows),len(pairs),flush=True)


if __name__ == '__main__':
    build()
