"""Fit the standard species adapter on genuine, identity-labelled lizard recaptures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from experiments.hsu_lizard_matching import OUTPUT, square_image
from experiments.graphs import OUT, ROOT
from experiments.lizard_recapture_data import CACHE, DEST as PANELS, catalog, crop, panel_rows
from experiments.lora_data import OUT as ADAPTERS, CONFIG, prepare, backbone
from experiments.lora_train import Tail, encode, train

DEST = OUT / '91_lizard_supervised_lora'
PREFIX = ROOT / 'outputs/external/baleariclizard_prefix91'


def training_photos():
    data, members = catalog()
    panels = pd.read_csv(PANELS / 'photos.csv')
    data = data[~data.identity.isin(panels.identity)]
    sizes = data.groupby('identity').date.nunique()
    rng = np.random.default_rng(91)
    indices = []
    for identity in rng.choice(sizes.index[sizes >= 4], 96, replace=False):
        animal = data[data.identity.eq(identity)]
        for date in rng.choice(animal.date.unique(), 4, replace=False):
            indices.append(rng.choice(animal.index[animal.date.eq(date)]))
    selected = panel_rows('fit91', data.loc[rng.permutation(indices)], members)
    assert len(selected) == 384 and not selected.duplicated(['identity', 'date']).any()
    assert set(selected.identity).isdisjoint(panels.identity)
    selected.to_csv(DEST/'training_photos.csv', index=False)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(crop, selected.itertuples(index=False)), start=1):
            if n % 50 == 0:
                print('prepared', n, '/', len(selected), flush=True)


def inputs():
    known = pd.concat([pd.read_csv(DEST/'training_photos.csv'), pd.read_csv(PANELS/'photos.csv')])
    known['key'] = known.image_id
    known['crop'] = [CACHE/(key+'.png') for key in known.key]
    # The augmentation helper uses integer seeds. These external row keys are
    # arbitrary and independent of the source identities and capture orders.
    known.index = np.random.default_rng(91).permutation(len(known)) + 100000
    with np.load(OUTPUT/'sift_matches.npz') as data:
        ids = data['image_ids']
    folder = PREFIX/'competition'
    folder.mkdir(exist_ok=True, parents=True)
    paths = []
    for key in ids:
        target = folder/(key+'.png')
        Image.fromarray(square_image(OUTPUT/'crops/body'/(key+'.png'))).save(target)
        paths.append(target)
    unknown = pd.DataFrame(dict(key=ids, crop=paths, role='test'), index=ids.astype(int))
    rows = pd.concat([known, unknown])[['key','role','crop','identity']]
    rows['role'] = rows.role.replace({'fit91':'gallery','cal':'tuning'})
    rows['orientation'] = 'ventral'
    rows.index.name = 'image_id'
    assert rows.index.is_unique and rows.key.is_unique
    rows[['key','role']].to_csv(DEST/'keys.csv')
    return rows


def fit():
    rows = inputs()
    torch.set_num_threads(3)
    net = backbone()
    prepare('balearic', net, rows=rows, target=DEST, folder=PREFIX)
    tail = Tail(net).cuda().eval()
    previous = torch.load(ADAPTERS/'lizard/adapter.pt', map_location='cpu', weights_only=True)
    assert previous['revision'] == CONFIG.revision
    assert set(previous['weights']) == {name for name, p in tail.named_parameters() if p.requires_grad}
    tail.load_state_dict(previous['weights'], strict=False)
    raw = np.load(PREFIX/'view0.npy', mmap_mode='r')
    original = encode(tail, raw, np.arange(len(rows)))
    np.save(DEST/'texas_adapter_vectors.npy', original)
    del tail, net, raw
    torch.cuda.empty_cache()
    train('balearic', rows=rows, folder=DEST, cache=PREFIX,
          val_ids=rows.index[rows.role.eq('tuning')], common_ids=rows.index[rows.role.eq('holdout')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['data', 'fit'])
    if parser.parse_args().stage == 'data':
        training_photos()
    else:
        fit()
