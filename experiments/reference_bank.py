"""Complete the gallery-tuned MiewID descriptors with consistent input sizes."""
import numpy as np
import torch
from sklearn.preprocessing import normalize

from experiments import graphs
from experiments.hsu_reproduction.features import Miew, embed

DEST = graphs.OUT / '62_reference_gallery'


def load_bank(kind):
    species = graphs.NAMES[kind]
    root = graphs.EMB / species
    sources = [root / f'{part}_miew_ft.npz' for part in ('gallery', 'holdout', 'test')]
    if kind == 'salamander':
        sources.append(graphs.ROOT / 'experiments/salamander_unordered/embeddings' / species / 'extra_miew_ft.npz')
    if kind == 'lynx':
        sources.extend([graphs.OUT / 'embeddings' / species / 'cal_miew_ft.npz',
                        graphs.ROOT / 'experiments/lynx_pair_verifier/embeddings' / species / 'tuning_miew_ft.npz'])
    more = DEST / 'embeddings' / species / 'remaining_miew_ft.npz'
    if more.exists():
        sources.append(more)
    bank = {}
    for path in sources:
        with np.load(path) as data:
            bank.update(zip(data['image_ids'].astype(int), data['vectors'], strict=True))
    return bank


def prepare(kind):
    species = graphs.NAMES[kind]
    rows = graphs.META[graphs.META.dataset.eq(species)]
    bank = load_bank(kind)
    missing = rows[~rows.index.isin(bank)].reset_index()
    if len(missing):
        model = Miew().cuda().eval()
        weights = graphs.EMB.parent / 'weights' / f'{species}.pt'
        model.load_state_dict(torch.load(weights, weights_only=True), strict=False)
        embed('miew_ft', model, missing, species, 'remaining', 440 if kind == 'turtle' else 512, destination=DEST)
        bank = load_bank(kind)
    assert set(rows.index) == set(bank)
    folder = DEST / kind
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / 'miew.npz', image_id=rows.index.to_numpy(), vectors=normalize(np.stack([bank[i] for i in rows.index])))
    print(kind, len(rows), 'complete', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for kind in ('salamander', 'lynx', 'turtle'):
        prepare(kind)
