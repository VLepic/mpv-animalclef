"""Rebuild turtle comparisons on unseen photographs using frozen cross-side heads."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from experiments.turtle_historical_head_lora import DEST as HIST

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments'
PRIOR=OUT/'168_turtle_cross_side_heads'
DEST=OUT/'169_turtle_cross_side_transfer'
FULL=('animals_a','animals_b')
MIX=('mixed_a','mixed_b')


def select():
    import pandas as pd
    from experiments.graphs import META
    from experiments.turtle_scute_data import sources
    from experiments.turtle_scute_eval import BIG
    from experiments.turtle_same_day_body import panels
    meta,dev=sources()
    existing=panels()
    historical=pd.read_csv(HIST/'photo_roles.csv')
    excluded=set(historical.loc[historical.role.isin(['gallery','epoch']),'identity'])|set(meta.identity.loc[dev['fit'].index])|set(meta.identity.loc[dev['cal'].index])
    used=set().union(*(set(g.index) for key,g in existing.items() if key!='test'))
    old=set().union(*(set(existing[k].index) for k in [*BIG,'common']))
    available=META[(META.dataset=='SeaTurtleID2022')&(META.split=='train')&(META.role!='gallery')&
                   ~META.identity.isin(excluded)&~META.index.isin(old)]
    assert len(available)==1075 and available.identity.nunique()==90
    rng=np.random.default_rng(169)
    # Allocate whole identities, balancing sample size while randomizing same-size ties.
    counts=available.identity.value_counts().sample(frac=1,random_state=169).sort_values(ascending=False,kind='stable')
    sides=[[],[]]
    sizes=[0,0]
    for animal,count in counts.items():
        i=int(rng.integers(2)) if sizes[0]==sizes[1] else int(np.argmin(sizes))
        sides[i].append(animal)
        sizes[i]+=count
    test=rng.permutation(existing['test'].index)
    assert len(test)==500
    records=[]
    for i,animals in enumerate(sides):
        rows=available[available.identity.isin(animals)]
        fresh=rng.permutation(rows.index[~rows.index.isin(used)])
        previous=rng.permutation(rows.index[rows.index.isin(used)])
        selected=np.r_[fresh,previous][:500]
        assert len(selected)==500
        mixed=np.r_[rng.choice(selected,250,replace=False),test[i*250:(i+1)*250]]
        for k,ids in [(FULL[i],selected),(MIX[i],mixed)]:
            data=META.loc[sorted(ids),['identity','date','role','split']].copy()
            data['panel']=k
            data['previous_panel_photo']=data.index.isin(used)
            records.append(data)
    df=pd.concat(records)
    assert set(df[df.panel==FULL[0]].identity).isdisjoint(df[df.panel==FULL[1]].identity)
    assert sum(~df[df.panel.isin(FULL)].previous_panel_photo)==266
    df.to_csv(DEST/'photos.csv')
    print(df.groupby('panel').identity.agg(known='count',animals='nunique').to_string(),flush=True)


def sets():
    import pandas as pd
    frame=pd.read_csv(DEST/'photos.csv')
    return {k:pd.Index(v.image_id,name='image_id') for k,v in frame.groupby('panel',sort=False)}


def heads():
    from animal_ablation.segmentation import AnimalSegmenter
    from experiments.turtle_head_crops import cached_head,DATA
    from experiments.turtle_historical_head_lora import crop_path
    with (DEST/'photos.csv').open() as source:
        both=sorted({int(r['image_id']) for r in csv.DictReader(source)})
    with (ROOT/'outputs/baseline/split_manifest.csv').open() as source:
        filenames={int(r['image_id']):r['path'] for r in csv.DictReader(source)}
    here=DEST/'heads'
    here.mkdir(exist_ok=True)
    stats=[]
    engine=None
    for i,key in enumerate(both):
        path=crop_path(key)
        if not path.exists():
            path=here/f'{key}.npz'
        if path.exists():
            with np.load(path) as old:
                info=json.loads(str(old['record']))
        else:
            if engine is None:
                engine=AnimalSegmenter(ROOT/'models/sam3.1_multiplex.pt')
            info=cached_head(key,DATA/filenames[key],path,engine)
        assert info['image_id']==key
        stats.append(dict(image_id=key,valid=info['valid'],path=str(path.relative_to(ROOT))))
        if (i+1)%200==0:
            print('heads',i+1,'/',len(both),flush=True)
    with (DEST/'masks.csv').open('w',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=['image_id','valid','path'])
        writer.writeheader()
        writer.writerows(stats)


def encode():
    import pandas as pd
    import joblib
    import torch
    from experiments import lora_data,lora_train
    from experiments.turtle_head_direction import describe
    torch.set_num_threads(3)
    all_rows=pd.read_csv(DEST/'masks.csv').set_index('image_id')
    rows=all_rows[all_rows.valid].copy()
    layout=json.loads((ROOT/'outputs/animal_sam_ablation/SeaTurtleID2022/segmentation_manifest.json').read_text())
    bodies={int(x['image_id']):x for x in json.loads((Path(layout['root'])/'records.json').read_text())}
    with ThreadPoolExecutor(max_workers=5) as pool:
        x=np.stack(list(pool.map(describe,((r.path,bodies[r.Index]) for r in rows.itertuples()))))
    clf=joblib.load(PRIOR/'side_model.joblib')
    order=pd.Index(clf.classes_)
    swap={'left':'right','right':'left','other':'other'}
    back=order.get_indexer([swap[k] for k in order])
    probs=(clf.predict_proba(x[:,0])+clf.predict_proba(x[:,1])[:,back])/2
    pd.DataFrame(probs,index=rows.index,columns=order).to_csv(DEST/'side_probabilities.csv')
    rows['crop']=[ROOT/p for p in rows.path]
    net=lora_data.backbone()
    # Only orientation-preserving images are used for inference.
    raw_loader=torch.utils.data.DataLoader(lora_data.Inputs(rows,0),batch_size=16,num_workers=4,pin_memory=True)
    with TemporaryDirectory(prefix='turtle_head_169_') as folder:
        start=0
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for batch in raw_loader:
                x=batch.cuda(non_blocking=True).float().div_(127.5).sub_(1)
                x=net.patch_embed(x)
                for stage in net.layers[:-1]:
                    x=stage(x)
                x=net.layers[-1].downsample(x)
                cpu=x.float().cpu().numpy()
                if not start:
                    prefix=np.lib.format.open_memmap(Path(folder)/'prefix.npy',mode='w+',dtype=np.float16,shape=(len(rows),*cpu.shape[1:]))
                prefix[start:start+len(cpu)]=cpu
                start+=len(cpu)
        assert start==len(rows)
        tail=lora_train.Tail(net).cuda().eval()
        outputs={}
        for name,path in [('frozen',None),('historical',HIST/'adapter.pt'),('cross',PRIOR/'adapter.pt')]:
            if path:
                state=torch.load(path,weights_only=True,map_location='cpu')
                tail.load_state_dict(state['weights'],strict=False)
            outputs[name]=lora_train.encode(tail,prefix,np.arange(len(rows)))
        np.savez(DEST/'vectors.npz',image_id=rows.index.to_numpy(),**outputs)
    pd.DataFrame({'image_id':rows.index}).to_csv(DEST/'encoded.csv',index=False)
    print('encoded',len(rows),flush=True)


def parents():
    from threadpoolctl import threadpool_limits
    from experiments.turtle_reciprocal_panels import rebuild
    from experiments.turtle_seasons import load
    with threadpool_limits(limits=4,user_api='blas'):
        meta,banks=load()
        rebuild(meta,banks,sets(),DEST)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['select','heads','encode','parents'])
    stage=args.parse_args().stage
    {'select':select,'heads':heads,'encode':encode,'parents':parents}[stage]()
