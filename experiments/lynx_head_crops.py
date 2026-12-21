"""Find the head inside each camera-trap lynx crop and cache a masked RGB patch."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from animal_ablation.segmentation import AnimalSegmenter
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'experiments/113_lynx_head_lora'
DATA = Path('/data/animal-clef-26-zcu-fav')
VIEWS = ('left','right','front')
PROMPTS = ['lynx head','cat head','cat face']


def head(key,source,record,folder,engine):
    x,y,r,b = record['crop_box']
    with Image.open(DATA/source) as im:
        rgb = np.asarray(im.convert('RGB').crop((x,y,r,b)))
    body_ok = record['status']=='sam_mask'
    if body_ok:
        with Image.open(folder/record['mask_path']) as im:
            body = np.asarray(im.convert('L').crop((x,y,r,b)))>0
    else:
        body = np.ones(rgb.shape[:2],dtype=bool)
    raw,info = engine.segment_animal(rgb,PROMPTS)
    found = info['status']=='sam_mask'
    overlap = (raw & body).sum()/max(1,raw.sum()) if found else 0.
    mask = raw & body if found else np.zeros_like(body)
    area = mask.sum()/max(1,body.sum())
    yy,xx = np.where(mask)
    shape = [0,0,0,0]
    h=w=0
    if len(xx):
        left,top,right,bottom = int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        w,h = right-left,bottom-top
        shape = [x+left,y+top,x+right,y+bottom]
    valid = bool(found and overlap>=.7 and 0<area<=.8 and min(w,h)>=24)
    color = np.zeros((1,1,3),np.uint8)
    if valid:
        cut = rgb[top:bottom,left:right].copy()
        cut[~mask[top:bottom,left:right]] = 0
        patch = Image.fromarray(cut)
        patch.thumbnail((512,512),Image.Resampling.LANCZOS)
        color = np.asarray(patch)
    return color,dict(image_id=key,valid=valid,body_mask=body_ok,found=found,overlap=float(overlap),
                      relative_area=float(area),box=shape,confidence=float(info['model_confidence']),prompt=info['prompt'])


def main():
    folder = Path(json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root'])
    records = {int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    with (DATA/'metadata.csv').open() as source:
        rows = [r for r in csv.DictReader(source) if r['dataset']=='LynxID2025' and r['orientation'] in VIEWS]
    target = DEST/'heads'
    target.mkdir(exist_ok=True)
    stats=[]
    engine=None
    for i,row in enumerate(rows):
        key = int(row['image_id'])
        path = target/f'{key}.npz'
        if path.exists():
            with np.load(path) as old:
                info=json.loads(str(old['record']))
        else:
            if engine is None:
                engine = AnimalSegmenter(ROOT/'models/sam3.1_multiplex.pt')
            color,info = head(key,row['path'],records[key],folder,engine)
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,color=color,record=json.dumps(info))
            tmp.replace(path)
        assert info['image_id']==key
        stats.append(dict(**info,orientation=row['orientation'],split=row['split']))
        if (i+1)%200==0:
            print('heads',i+1,'of',len(rows),flush=True)
    with (DEST/'masks.csv').open('w',newline='') as dest:
        writer = csv.DictWriter(dest,fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)


if __name__=='__main__':
    main()
