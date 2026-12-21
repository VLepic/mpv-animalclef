"""Extract SAM 3.1 head masks and image crops for the turtle verification panels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from animal_ablation.segmentation import AnimalSegmenter

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'experiments/73_turtle_heads'
PANELS = ROOT/'experiments/pair_mlp/run/SeaTurtleID2022'
DATA = Path('/data/animal-clef-26-zcu-fav')


def cached_head(key, source_path, path, engine):
    if not path.exists():
        with Image.open(source_path) as source:
            rgb = np.asarray(source.convert('RGB'))
        mask, info = engine.segment_animal(rgb,['turtle head', 'turtle face'])
        valid = info['status']=='sam_mask'
        if valid:
            y,x = np.nonzero(mask)
            x0,y0,x1,y1 = int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
            crop = Image.fromarray(rgb[y0:y1,x0:x1])
            crop.thumbnail((640,640),Image.Resampling.LANCZOS)
            head = Image.fromarray(mask[y0:y1,x0:x1]).resize(crop.size, Image.Resampling.NEAREST)
            color = np.array(crop)
            color[~np.asarray(head)] = 0
            body = np.asarray(head)
            box = [x0,y0,x1,y1]
        else:
            box = [0,0,0,0]
            color = np.zeros((1,1,3),'uint8')
            body = np.zeros((1,1),bool)
        rec = dict(image_id=key, valid=valid, prompt=info['prompt'], confidence=info['model_confidence'],
                   fraction=float(mask.mean()) if valid else 0., box=box)
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, color=color, mask=body, record=json.dumps(rec))
        temporary.replace(path)
    with np.load(path) as old:
        rec = json.loads(str(old['record']))
    assert rec['image_id']==key
    return rec


def main(training=False):
    crop_dir = DEST/'heads'
    crop_dir.mkdir(exist_ok=True)
    with (DATA/'metadata.csv').open() as source:
        rows = {int(row['image_id']): row for row in csv.DictReader(source)}
    engine = AnimalSegmenter(ROOT/'models/sam3.1_multiplex.pt')
    records = []
    for role in (('train',) if training else ('tune', 'holdout', 'test')):
        with (PANELS/role/'images.csv').open() as source:
            ids = [int(row['image_id']) for row in csv.DictReader(source)]
        for key in ids:
            path = crop_dir/f'{key}.npz'
            rec = cached_head(key, DATA/rows[key]['path'], path, engine)
            records.append(dict(role=role, **rec))
            if len(records)%100==0: print('head masks',len(records),flush=True)
    assert len(records)==len({r['image_id'] for r in records})==(768 if training else 1268)
    output=(DEST.parent/'74_turtle_head_lora/train_masks.csv') if training else (DEST/'masks.csv')
    with output.open('w',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print('valid masks',sum(r['valid'] for r in records),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    main(parser.parse_args().train)
