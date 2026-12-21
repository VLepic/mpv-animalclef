"""Prepare disjoint development identities and cache the missing turtle head masks."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'experiments/122_turtle_facial_scutes'
SOURCE = ROOT/'experiments/97_turtle_small_cross_year'
OLD = ROOT/'experiments/73_turtle_heads/heads'


def sources():
    import pandas as pd
    meta = pd.read_csv('/data/animal-clef-26-zcu-fav/metadata.csv').set_index('image_id')
    panels = {p.stem.removesuffix('_predictions'):pd.read_csv(p,dtype={'before':str}).set_index('image_id').before
              for p in sorted(SOURCE.glob('*_predictions.csv'))}
    held = set(meta.loc[pd.Index(set().union(*(set(base.index) for base in panels.values()))),'identity'].dropna())
    development = ROOT/'experiments/pair_mlp/run/SeaTurtleID2022'
    for role,original in [('fit','train'),('cal','tune')]:
        rows = pd.read_csv(development/original/'images.csv')
        ids = pd.Index(rows.loc[~rows.identity.isin(held),'image_id'])
        panels[role] = pd.Series(index=ids,dtype=object)
    assert len(panels['fit'])==451 and len(panels['cal'])==229
    fit,cal = [set(meta.loc[panels[k].index,'identity']) for k in ('fit','cal')]
    assert len(fit)==67 and len(cal)==41 and fit.isdisjoint(cal) and not held.intersection(fit|cal)
    return meta,panels


def inventory():
    import pandas as pd
    meta,panels = sources()
    full = pd.concat([meta.loc[p.index,['identity','path','date']].assign(role=role) for role,p in panels.items()])
    full.to_csv(DEST/'photos.csv')


def heads():
    import numpy as np
    from animal_ablation.segmentation import AnimalSegmenter
    from experiments.turtle_head_crops import cached_head, DATA
    with (DEST/'photos.csv').open() as source:
        rows = {int(r['image_id']):r for r in csv.DictReader(source)}
    folder = DEST/'heads'
    folder.mkdir(exist_ok=True)
    engine = None
    stats = []
    for key,r in sorted(rows.items()):
        filename = f'{key}.npz'
        old = OLD/filename
        path = old if old.is_file() else folder/filename
        if not path.is_file() and engine is None:
            engine = AnimalSegmenter(ROOT/'models/sam3.1_multiplex.pt')
        if path.is_file():
            with np.load(path) as arrays:
                record = json.loads(str(arrays['record']))
            assert record['image_id']==key
        else:
            record = cached_head(key,DATA/r['path'],path,engine)
        stats.append(dict(**record,archive=path.parent==OLD))
        if len(stats)%250==0:
            print('Head masks',len(stats),'of',len(rows),flush=True)
    with (DEST/'masks.csv').open('w',newline='') as destination:
        writer = csv.DictWriter(destination,fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)


def calibration_parent():
    import cv2
    import torch
    from threadpoolctl import threadpool_limits
    from experiments import turtle_capture_bouts as bouts, turtle_seasons as seasons
    meta,_ = seasons.load()
    _,panels = sources()
    rows = meta.loc[panels['cal'].index].reset_index()
    rows.image_id = rows.image_id.astype(str)
    rows['orientation'] = ''
    folder = DEST/'calibration_parent'
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    with threadpool_limits(limits=4,user_api='blas'):
        bouts.make_parent(meta,rows,folder,'scute_cal')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['inventory','heads','parent'])
    mode = parser.parse_args().stage
    {'inventory':inventory,'heads':heads,'parent':calibration_parent}[mode]()
