"""Reproduce the lynx competition parent and rebuild it on labelled panels."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX, OUTPUT, atomic_npz, splits
from experiments.hsu_reproduction.features import embed, load_global
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.refine import stage_b
from experiments.hsu_reproduction.stage_a import embeddings, fit_calibrations, stage_a
from experiments.lynx_patch_matching import run as patch
from experiments import graphs
from experiments.reference_bank import load_bank

DEST = graphs.OUT/'84_lynx_full_panel'


def samples(meta,views):
    roles=pd.read_csv(graphs.ROOT/'experiments/lynx_pair_verifier/split.csv')
    trained=roles.loc[roles.partition.isin(['train','cal']),'identity']
    available=meta[meta.split.eq('train') & meta.role.ne('gallery') & ~meta.identity.isin(trained)]
    assert len(available)==1122
    test=views['test'].orientation.value_counts()
    rng=np.random.default_rng(84)
    chosen=np.sort(np.concatenate([rng.choice(available.loc[available.orientation.eq(s)].image_id.to_numpy(),
                                               int(n),replace=False) for s,n in test.sort_index().items()]).astype(int))
    panel=available.set_index(available.image_id.astype(int)).loc[chosen].reset_index(drop=True)
    assert panel.orientation.value_counts().to_dict()==test.to_dict()
    known=panel.identity.isin(views['gallery'].identity)
    panel.assign(in_miew_gallery=known).to_csv(DEST/'panel_photos.csv',index=False)
    return {'mixed':panel,'familiar':panel[known].reset_index(drop=True),'unseen':panel[~known].reset_index(drop=True)}


def feature_files(panels, destination=DEST):
    banks={'miew_ft':load_bank('lynx'),'dino':graphs.archives(LYNX,'dino')}
    path=graphs.ROOT/'experiments/lynx_pair_verifier/embeddings'/LYNX/'tuning_dino.npz'
    with np.load(path) as data:
        banks['dino'].update(zip(data['image_ids'].astype(int),data['vectors'],strict=True))
    rows=panels['mixed']
    missing=rows[~rows.image_id.astype(int).isin(banks['dino'])]
    if len(missing):
        extra=destination/'embeddings'/LYNX/'missing_dino.npz'
        if not extra.exists():
            net=load_global('dino').cuda().eval()
            embed('dino',net,missing,LYNX,'missing',518,destination=destination)
            del net
        with np.load(extra) as data:
            assert data['image_ids'].tolist()==missing.image_id.tolist()
            banks['dino'].update(zip(data['image_ids'].astype(int),data['vectors'],strict=True))
    for role,frame in panels.items():
        for name,bank in banks.items():
            atomic_npz(destination/'embeddings'/LYNX/f'{role}_{name}.npz',image_ids=frame.image_id.to_numpy(dtype=str),
                       vectors=np.stack([bank[int(i)] for i in frame.image_id]))


class Subset:
    def __init__(self,parent,positions):
        self.parent,self.positions=parent,positions

    def counts(self,pairs):
        return self.parent.counts(self.positions[pairs])


def seed_counts(pool,ids,holdout):
    index=pd.Index(ids)
    target=index.get_indexer(holdout.image_id)
    tag=hashlib.sha256(','.join(holdout.image_id).encode()).hexdigest()[:12]
    suffix='_mirror' if pool.flip else ''
    path=OUTPUT/'counts'/LYNX/f'holdout_512_{tag}{suffix}.npz'
    with np.load(path) as data:
        a,b=np.where(data['counts']>=0)
        mask=(target[a]>=0)&(target[b]>=0)
        a,b=a[mask],b[mask]
        i,j=target[a],target[b]
        if not pool.flip:
            i,j=np.minimum(i,j),np.maximum(i,j)
        missing=pool.cache[i,j]<0
        pool.cache[i[missing],j[missing]]=data['counts'][a[missing],b[missing]]


def partitions(role,rows,local,mirror,calibration,root):
    initial,representatives,_=stage_a(LYNX,role,rows,local,calibration,80,reciprocal_weight=.25,
                                       primary_root=root,feature_root=root)
    direct=embeddings(LYNX,role,'miew_ft',rows,destination=root)
    final=stage_b(rows,representatives,direct,local,mirror,80)
    return {'A_HDBSCAN':initial,'A':representatives,'F':final}


def disagreements(a,b):
    return int(np.count_nonzero((a[:,None]==a)^(b[:,None]==b))//2)


def hardnet_bank(panel, destination=DEST):
    path=destination/'hardnet_body.npz'
    if not path.exists():
        model=HardNet().cuda().eval()
        weight=Path(torch.hub.get_dir())/'checkpoints/checkpoint_liberty_with_aug.pth'
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==json.loads((patch.DEST/'metrics.json').read_text())['pretrained_sha256']
        records={r['image_id']:r for r in json.loads((patch.SEG/'records.json').read_text())}
        xy=np.zeros((len(panel),patch.WIDTH,2),np.float32)
        desc=np.zeros((len(panel),patch.WIDTH,128),np.float32)
        n=np.zeros(len(panel),int)
        with ThreadPoolExecutor(4) as threads,torch.inference_mode():
            for i,feature in enumerate(threads.map(lambda row:patch.extract(row,records),panel.itertuples())):
                if feature is None:
                    continue
                locations,_,scales=feature
                imgs=torch.from_numpy(scales[patch.SCALES.index(10)][:,None]).cuda().float()/255
                x=model(imgs).cpu().numpy()
                n[i]=len(x)
                xy[i,:len(x)],desc[i,:len(x)]=locations,x
        atomic_npz(path,image_ids=panel.image_id.to_numpy(dtype=str),xy=xy,desc=desc,n=n)
    return np.load(path)


def final_stage(role,rows,labels,local,bank,destination=DEST):
    pos=pd.Index(bank['image_ids']).get_indexer(rows.image_id)
    assert min(pos)>=0
    features={}
    vectors={}
    xy,desc,n=(bank[k] for k in ('xy','desc','n'))
    for i,p in enumerate(pos):
        if n[p]:
            features[i]=(xy[p,:n[p]],)
            vectors[i]=desc[p,:n[p]]
    pairs=patch.candidates(rows,role,feature_root=destination)
    data=pd.DataFrame(pairs,columns=['i','j','miew'])
    data['hardnet_10']=patch.pair_scores(features,vectors,pairs)
    data['lg']=local.counts(data[['i','j']].to_numpy())
    return finish(labels,data,role,destination)


def finish(labels,data,role,destination=DEST):
    if role!='test':
        data.to_csv(destination/f'{role}_local_pairs.csv',index=False)
    data=data.assign(score=np.log1p(data.lg.astype(float))+.25*np.log1p(data.hardnet_10))
    cut=json.loads((patch.DEST/'lightglue_metrics.json').read_text())['lightglue_plus_hardnet_10']['threshold']
    return patch.merge(labels,data,'score',cut)


def reproduce(views,calibration):
    records=[]
    parent=pd.read_csv(graphs.OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    common=pd.read_csv(graphs.OUT/'64_lynx_patch_geometry/holdout_geometry.csv').set_index('image_id').base
    for role in ('test','holdout'):
        rows=views[role]
        local=LocalEvidence(LYNX,role,rows,512)
        mirror=LocalEvidence(LYNX,role,rows,512,flip=True)
        with np.load(OUTPUT/'combined_k80_p512/partitions'/f'{LYNX}_{role}.npz') as saved:
            assert saved['image_ids'].tolist()==rows.image_id.tolist()
            for threads in (4,1,2,8):
                with threadpool_limits(limits=threads,user_api='blas'):
                    parts=partitions(role,rows,local,mirror,calibration,OUTPUT)
                diff={name:disagreements(saved[name],value) for name,value in parts.items()}
                records.append(dict(role=role,blas=threads,**diff))
                if not any(diff.values()):
                    break
            else:
                raise ValueError(f'Could not reproduce archived lynx stages: {records}')
        if role=='test':
            data=pd.read_csv(patch.DEST/'competition/pair_scores.csv')
            assert np.array_equal(rows.image_id.iloc[data.i].to_numpy(dtype=int),data.image_id_a.to_numpy())
            assert np.array_equal(rows.image_id.iloc[data.j].to_numpy(dtype=int),data.image_id_b.to_numpy())
            target=parent
        else:
            data=pd.read_csv(patch.DEST/'scores_lightglue.csv').query("role=='holdout'").copy()
            offset=pd.read_csv(patch.DEST/'images.csv').query("role=='holdout'").idx.min()
            data[['i','j']]-=offset
            target=common
        new=finish(parts['F'],data,role)
        records[-1]['final']=disagreements(target.loc[rows.image_id.astype(int)].to_numpy(),new)
        assert records[-1]['final']==0,records[-1]
    pd.DataFrame(records).to_csv(DEST/'reproduction.csv',index=False)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(patch.SEED)
    meta,_,all_views=splits()
    views=all_views[LYNX]
    cal=fit_calibrations(LYNX,views['gallery'],LocalEvidence(LYNX,'gallery',calibration_rows(views['gallery']),512))
    reproduce(views,cal)
    panels=samples(meta[meta.dataset.eq(LYNX)],views)
    feature_files(panels)
    mixed=panels['mixed']
    positions=pd.Index(mixed.image_id)
    pools=[LocalEvidence(LYNX,'mixed',mixed,512,flip=value,destination=DEST) for value in (False,True)]
    for pool in pools:
        seed_counts(pool,positions,views['holdout'])
    with hardnet_bank(mixed) as bank:
        for role,rows in panels.items():
            local,mirror=(Subset(pool,positions.get_indexer(rows.image_id)) for pool in pools)
            parts=partitions(role,rows,local,mirror,cal,DEST)
            parts['final']=final_stage(role,rows,parts['F'],local,bank)
            pd.DataFrame(parts,index=pd.Index(rows.image_id,name='image_id')).to_csv(DEST/f'{role}_parent.csv')
            print(role,len(rows),'groups',len(set(parts['final'])),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
