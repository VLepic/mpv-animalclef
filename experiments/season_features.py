"""Prepare frozen descriptors for calendar-blocked turtle experiments."""
import numpy as np
import torch

from experiments import graphs
from experiments.hsu_reproduction.features import load_global,embed

DEST=graphs.OUT/'71_turtle_seasons'
SPECIES=graphs.NAMES['turtle']


def main():
    torch.set_num_threads(2)
    rows=graphs.META[graphs.META.dataset.eq(SPECIES)]
    dino=graphs.archives(SPECIES,'dino')
    with np.load(graphs.EMB/SPECIES/'test_dino.npz') as data:
        dino.update(zip(data['image_ids'].astype(int),data['vectors'],strict=True))
    missing=rows[~rows.index.isin(dino)].reset_index()
    extra=DEST/'embeddings'/SPECIES/'remaining_dino.npz'
    if not extra.exists():
        net=load_global('dino').cuda().eval()
        embed('dino',net,missing,SPECIES,'remaining',518,destination=DEST)
        del net
    with np.load(extra) as data:
        assert np.array_equal(data['image_ids'].astype(int),missing.image_id)
        dino.update(zip(data['image_ids'].astype(int),data['vectors'],strict=True))
    assert set(dino)==set(rows.index)
    np.savez(DEST/'dino.npz',image_id=rows.index.to_numpy(),vectors=np.stack([dino[i] for i in rows.index]))
    net=load_global('miew').cuda().eval()
    embed('miew',net,rows.reset_index(),SPECIES,'all',440,destination=DEST)


if __name__=='__main__':
    main()
