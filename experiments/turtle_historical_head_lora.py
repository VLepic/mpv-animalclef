"""Fit MegaDescriptor on early turtle heads with disjoint selection and evaluation animals."""
import argparse
import csv
import json
from pathlib import Path

from experiments.turtle_scute_data import DEST as SCUTES, OLD, ROOT

DEST = ROOT/'experiments/123_turtle_historical_head_lora'


def selection():
    import numpy as np
    import pandas as pd
    from experiments.turtle_scute_data import sources
    meta,panels = sources()
    excluded = set(meta.loc[pd.Index(set().union(*(set(base.index) for role,base in panels.items() if role!='fit'))),'identity'].dropna())
    old = set(meta.identity.loc[panels['fit'].index])
    pool = meta[meta.dataset.eq('SeaTurtleID2022') & meta.split.eq('train') & ~meta.identity.isin(excluded) &
                pd.to_datetime(meta.date,errors='coerce').dt.year.lt(2019)]
    sizes = pool.identity.value_counts()
    rng = np.random.default_rng(123)
    available = sorted(set(sizes.index[sizes.ge(3)])-old)
    epoch = set(rng.choice(available,20,replace=False))
    chosen = []
    for name,g in pool.groupby('identity'):
        days = [list(rng.permutation(by_day.index)) for _,by_day in g.groupby('date')]
        rng.shuffle(days)
        picks = []
        while len(picks)<min(16,len(g)):
            for d in days:
                if d and len(picks)<16:
                    picks.append(d.pop())
        chosen.extend(picks)
    rows = pool.loc[sorted(chosen),['identity','date','path']]
    rows['role'] = np.where(rows.identity.isin(epoch),'epoch','gallery')
    assert rows.index.is_unique and rows.identity.nunique()==178 and rows.groupby('identity').size().max()<=16
    assert not epoch.intersection(old) and not set(rows.identity).intersection(excluded)
    rows.to_csv(DEST/'historical_photos.csv')


def crop_path(key):
    paths = [OLD/f'{key}.npz',SCUTES/'heads'/f'{key}.npz',DEST/'heads'/f'{key}.npz']
    return next((p for p in paths if p.is_file()),paths[-1])


def heads():
    import numpy as np
    from animal_ablation.segmentation import AnimalSegmenter
    from experiments.turtle_head_crops import DATA, cached_head
    (DEST/'heads').mkdir(exist_ok=True)
    with (DEST/'historical_photos.csv').open() as source:
        rows = list(csv.DictReader(source))
    stats = []
    model = None
    for r in rows:
        key = int(r['image_id'])
        path = crop_path(key)
        if not path.exists():
            if model is None:
                model = AnimalSegmenter(ROOT/'models/sam3.1_multiplex.pt')
            info = cached_head(key,DATA/r['path'],path,model)
        else:
            with np.load(path) as old:
                info = json.loads(str(old['record']))
        assert info['image_id']==key
        stats.append(dict(**info,role=r['role'],identity=r['identity']))
        if len(stats)%250==0:
            print('Historical masks',len(stats),'of',len(rows),flush=True)
    with (DEST/'historical_masks.csv').open('w',newline='') as target:
        writer = csv.DictWriter(target,fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)


def train():
    import numpy as np
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits
    from experiments import lora_data, lora_train
    from experiments.turtle_scute_data import sources
    meta,panels = sources()
    historical = pd.read_csv(DEST/'historical_photos.csv').set_index('image_id')
    faces = pd.concat([pd.read_csv(SCUTES/'masks.csv')[['image_id','valid']],
                       pd.read_csv(DEST/'historical_masks.csv')[['image_id','valid']]]).drop_duplicates()
    assert faces.image_id.is_unique
    keys = pd.Index(sorted(faces.image_id),name='image_id')
    rows = meta.loc[keys,['identity','orientation']].copy()
    rows['role'] = historical.role.reindex(keys).fillna('evaluation')
    rows['valid'] = faces.set_index('image_id').loc[keys,'valid']
    rows.assign(path=[str(crop_path(k).relative_to(ROOT)) for k in keys]).to_csv(DEST/'photo_roles.csv')
    valid = rows[rows.valid].copy()
    valid['crop'] = [crop_path(k) for k in valid.index]
    selection = valid.index[valid.role.eq('epoch')].to_numpy()
    cache = Path('/tmp/animalclef123-turtle-head-prefix')
    with threadpool_limits(limits=3,user_api='blas'):
        torch.set_num_threads(3)
        model = lora_data.backbone()
        lora_data.prepare('turtle',model,rows=valid,target=DEST,folder=cache)
        del model
        torch.cuda.empty_cache()
        lora_train.train('turtle',rows=valid,folder=DEST,cache=cache,val_ids=selection,common_ids=panels['common'].index.to_numpy())
        tail = lora_train.Tail(lora_data.backbone()).cuda().eval()
        previous = ROOT/'experiments/74_turtle_head_lora'
        checkpoint = torch.load(previous/'adapter.pt',weights_only=True,map_location='cpu')
        assert checkpoint['revision']==lora_data.CONFIG.revision
        assert set(checkpoint['weights'])=={n for n,p in tail.named_parameters() if p.requires_grad}
        tail.load_state_dict(checkpoint['weights'],strict=False)
        prefix = np.load(cache/'view0.npy',mmap_mode='r')
        adapted = lora_train.encode(tail,prefix,np.arange(len(valid)))
        np.savez(DEST/'previous_vectors.npz',image_id=valid.index.to_numpy(),adapted=adapted)
        with np.load(previous/'vectors.npz') as data:
            prior = pd.Index(data['image_id'])
            overlap = valid.index.intersection(prior)
            a = adapted[valid.index.get_indexer(overlap)]
            b = data['adapted'][prior.get_indexer(overlap)]
            cosine = np.einsum('ij,ij->i',a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
            assert cosine.min()>.999
            (DEST/'reproduction.json').write_text(json.dumps(dict(photos=len(overlap),min_cosine=float(cosine.min()),
                 median_cosine=float(np.median(cosine))),indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['selection','heads','train'])
    mode = parser.parse_args().stage
    {'selection':selection,'heads':heads,'train':train}[mode]()
