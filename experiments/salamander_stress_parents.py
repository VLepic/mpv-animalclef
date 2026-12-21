"""Rebuild full salamander parents on the four appearance-selected labelled panels."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction import regions
from experiments.hsu_reproduction.data import SALAMANDER,atomic_npz,splits
from experiments.hsu_reproduction.features import MIEW_SIZE,Miew,embed
from experiments.hsu_reproduction.refine import stage_c_salamander
from experiments.hsu_reproduction.run import get_models
from experiments.hsu_reproduction.stage_a import cosine, stage_a
from experiments import salamander_density_transfer as transfer
from experiments import salamander_parent_post as post
from experiments import salamander_parent_verifier as reg
from experiments import salamander_reference_overlap as overlap
from experiments.graphs import META
from experiments.salamander_expanded_density import bank
from experiments.salamander_full_parent import DEST as FULL,PanelEvidence,disagreements
from experiments.salamander_connected_training import DEST,STRESS,designs


def archive(rows,required):
    ids,arrays = [],{}
    for panel in ('new0','new1','additional'):
        root = FULL if panel!='additional' else DEST
        if panel=='additional':
            missing = required.difference(pd.Index(ids))
            if not len(missing):
                break
            frame = rows.loc[missing].reset_index()
            frame.image_id = frame.image_id.astype(str)
            embed('miew',Miew().cuda().eval(),frame,SALAMANDER,panel,MIEW_SIZE,destination=root)
            with patch.object(regions,'OUTPUT',root):
                regions.region_features(frame,panel)
        with np.load(root/'embeddings'/SALAMANDER/f'{panel}_miew.npz') as data:
            index = data['image_ids'].astype(int)
            values = dict(raw=data['vectors'])
        with np.load(root/'regions'/f'salamander_{panel}.npz') as data:
            assert np.array_equal(index,data['image_ids'].astype(int))
            values.update({k:data[k] for k in data.files if k!='image_ids'})
        ids.extend(index)
        for k,v in values.items():
            arrays.setdefault(k,[]).append(v)
    index = pd.Index(ids)
    assert index.is_unique and not len(required.difference(index))
    return index,{k:np.concatenate(v) for k,v in arrays.items()}


def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    ordered = META[META.dataset.eq(SALAMANDER)].sort_index()
    chosen = pd.read_csv(STRESS/'selected_groups.csv',dtype={'cluster':str})
    queries = {k:pd.read_csv(STRESS/f'{k}.csv').set_index('image_id').cluster for k in chosen.panel}
    required = pd.Index(np.unique(np.concatenate([v.index for v in queries.values()])),name='image_id')
    idx,arrays = archive(ordered,required)
    cal,cls = get_models(SALAMANDER,splits()[2][SALAMANDER]['gallery'],SimpleNamespace(points=512))
    vectors,shared = bank(ordered)
    shared.path = DEST/'counts.npz'
    with np.load(shared.path if shared.path.exists() else STRESS/'counts.npz') as cache:
        shared.cache = cache['counts']
    data = pd.read_csv(post.spot.ABLATION/'input_rows.csv',dtype=str).fillna('')
    rows,raw,_ = post.load()
    assert list(rows.index)==list(data.image_id.astype(int))
    pattern_ids,features = transfer.dorsal_features()
    r,sim = reg.inputs()
    design = designs()[0]['fold0']
    path_reg = DEST/'registration.csv'
    if not path_reg.exists():
        shutil.copyfile(FULL/'registration.csv',path_reg)
    with patch.object(reg,'DEST',DEST):
        model,cut = reg.verifier(r,sim,'fold0',design)
    pattern, floor = transfer.verifier(design['fit'],design['cal'],pattern_ids,features)
    logs = []
    for record in chosen.itertuples():
        panel = record.panel
        input_labels = queries[panel]
        query = input_labels.index
        path = DEST/f'{panel}_stages.csv'
        if path.exists():
            result = pd.read_csv(path,dtype=str).set_index('image_id')
            result.index = result.index.astype(int)
            assert result.index.equals(query)
        else:
            frame = ordered.loc[query].reset_index()
            frame.image_id = frame.image_id.astype(str)
            pos,sub = ordered.index.get_indexer(query),idx.get_indexer(query)
            assert min(pos.min(),sub.min())>=0
            local = PanelEvidence(shared,pos)
            with TemporaryDirectory() as work:
                tmp = Path(work)
                for name,model_data in vectors.items():
                    atomic_npz(tmp/'embeddings'/SALAMANDER/f'stress_{name}.npz',
                               image_ids=model_data['image_ids'][pos],vectors=model_data['vectors'][pos])
                initial,a,_ = stage_a(SALAMANDER,'stress',frame,local,cal,80,reciprocal_weight=.25,primary_root=tmp,feature_root=tmp)
                assert disagreements(initial,input_labels)==0
                embedding = arrays['raw'][sub]
                c = stage_c_salamander(frame,a,embedding,local)
                f = regions.stage_e(frame,c,cosine(embedding),{k:v[sub] for k,v in arrays.items() if k!='raw'},cls)
                result = pd.DataFrame(dict(A_HDBSCAN=initial.astype(str),A=a.astype(str),C=c.astype(str),F=f.astype(str)),index=query)
                available = ordered[ordered.split.eq('train') & ~ordered.index.isin(query)]
                with patch.object(overlap,'DEST',DEST):
                    densities,_ = overlap.compute(panel,'reference',query,result.A_HDBSCAN,available,ordered,vectors,shared,cal,tmp)
            with patch.object(post,'DEST',DEST):
                result['spots'] = post.veto(data,raw,result.F,panel,[])
            with patch.object(reg,'DEST',DEST):
                result['visual49'] = reg.apply(r,sim,result.spots,model,cut)
            result['pattern63'] = transfer.pattern_parent(result.visual49,pattern_ids,features,pattern,floor)
            result['density107'] = post.repeat_split(densities,result.pattern63,rows,raw)
            result.to_csv(path)
            atomic_npz(shared.path,counts=shared.cache)
        assert not disagreements(input_labels,result.A_HDBSCAN)
        group = pd.Index(np.fromstring(record.members,sep=',',dtype=int))
        for name,values in result.items():
            labels = values.loc[group]
            full = values.index[values.isin(labels.unique())]
            logs.append(dict(panel=panel,stage=name,selected=len(group),partitions=labels.nunique(),
                             unrelated_photos=len(full.difference(group)),unchanged=(labels.nunique()==1 and len(full)==len(group))))
        print(panel,logs[-1],flush=True)
    pd.DataFrame(logs).to_csv(DEST/'membership.csv',index=False)


if __name__=='__main__':
    build()
