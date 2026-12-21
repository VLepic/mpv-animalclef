"""Recompute the image competition baseline for labelled photographs mixed with test neighbours."""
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
from experiments.hsu_reproduction.data import SALAMANDER,OUTPUT,atomic_npz,splits
from experiments.hsu_reproduction.refine import stage_c_salamander
from experiments.hsu_reproduction.run import get_models
from experiments.hsu_reproduction.stage_a import cosine, stage_a
from experiments import salamander_density_transfer as transfer
from experiments import salamander_parent_post as post
from experiments import salamander_parent_verifier as reg
from experiments import salamander_reference_overlap as overlap
from experiments.graphs import META, OUT
from experiments.salamander_expanded_density import bank, AnchoredCounts
from experiments.salamander_full_parent import DEST as FULL,PanelEvidence

DEST = OUT/'147_salamander_mixed_panels'
PANELS = ('new0','new1','holdout')


def select():
    test = pd.read_csv(FULL/'test_stages.csv').set_index('image_id')
    giant = test.index[test.density107.eq(test.density107.value_counts().idxmax())]
    assert len(giant)==52 and META.orientation.loc[giant].eq('top').all()
    with np.load(OUT/'138_salamander_masked_miew/vectors.npz') as data:
        ids = pd.Index(data['ids'])
        v = data['body']
    score = np.partition(v@v[ids.get_indexer(giant)].T,-5,axis=1)[:,-5:].mean(axis=1)
    affinity = pd.Series(score,index=ids)
    chosen = {}
    for j,panel in enumerate(PANELS):
        labelled = pd.read_csv(FULL/f'{panel}_stages.csv').set_index('image_id').index
        for k,mode in enumerate(('uniform','neighbours')):
            rng = np.random.default_rng(14700+2*j+k)
            photos = []
            for view,total,known in [('top',391,120 if panel=='holdout' else 196),('right',296,148),('left',2,0)]:
                pool = labelled[META.orientation.loc[labelled].eq(view)]
                weights = None
                if view=='top' and mode=='neighbours':
                    ranks = affinity.loc[pool].rank(pct=True).to_numpy()
                    weights = np.exp(4*ranks)
                    weights /= weights.sum()
                photos.extend(rng.choice(pool,known,replace=False,p=weights))
                anchors = giant if view=='top' and mode=='neighbours' else []
                other = test.index[META.orientation.loc[test.index].eq(view)].difference(anchors)
                photos.extend(anchors)
                photos.extend(rng.choice(other,total-known-len(anchors),replace=False))
            ix = pd.Index(np.sort(photos),name='image_id')
            assert len(ix)==689 and ix.is_unique
            chosen[f'{panel}_{mode}'] = ix
    return chosen,giant


def archives(panel):
    parts = []
    arrays = {}
    for name in (panel,'test'):
        root = OUTPUT if name in ('holdout','test') else FULL
        with np.load(root/'embeddings'/SALAMANDER/f'{name}_miew.npz') as data:
            idx = pd.Index(data['image_ids'].astype(int))
            raw = data['vectors']
        with np.load(root/'regions'/f'salamander_{name}.npz') as data:
            assert np.array_equal(data['image_ids'].astype(int),idx)
            values = {k:data[k] for k in data.files if k!='image_ids'}
        parts.extend(idx)
        for k,v in dict(raw=raw,**values).items():
            arrays.setdefault(k,[]).append(v)
    return pd.Index(parts),{k:np.concatenate(v) for k,v in arrays.items()}


def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    ordered = META[META.dataset.eq(SALAMANDER)].sort_index()
    designs,giant = select()
    paths = []
    cal,cls = get_models(SALAMANDER,splits()[2][SALAMANDER]['gallery'],SimpleNamespace(points=512))
    vectors,shared = bank(ordered)
    shared.path = DEST/'counts.npz'
    source = shared.path if shared.path.exists() else FULL/'counts.npz'
    with np.load(source) as bundle:
        shared.cache = bundle['counts']
    counts = AnchoredCounts(shared,ordered,'test')
    data = pd.read_csv(post.spot.ABLATION/'input_rows.csv',dtype=str).fillna('')
    rows,raw,_ = post.load()
    assert list(rows.index)==list(data.image_id.astype(int))
    pattern_ids,features = transfer.dorsal_features()
    r,sim = reg.inputs()
    schedules = reg.folds()
    if not (DEST/'registration.csv').exists():
        shutil.copyfile(FULL/'registration.csv',DEST/'registration.csv')
    for panel in PANELS:
        idx,arrays = archives(panel)
        fold = schedules['original' if panel=='holdout' else panel]
        with patch.object(reg,'DEST',DEST):
            model, cut = reg.verifier(r,sim,panel,fold)
        pattern, floor = transfer.verifier(fold['fit'],fold['cal'],pattern_ids,features)
        for role,query in designs.items():
            if not role.startswith(panel+'_'):
                continue
            path = DEST/f'{role}_stages.csv'
            paths.append(ordered.loc[query,['split','orientation']].assign(panel=role,in_large_group=query.isin(giant)))
            if path.exists():
                continue
            frame = ordered.loc[query].reset_index()
            frame.image_id = frame.image_id.astype(str)
            pos = ordered.index.get_indexer(query)
            sub = idx.get_indexer(query)
            assert min(sub.min(),pos.min())>=0
            local = PanelEvidence(counts,pos)
            with TemporaryDirectory() as work:
                tmp = Path(work)
                for name,model_data in vectors.items():
                    atomic_npz(tmp/'embeddings'/SALAMANDER/f'mixed_{name}.npz',
                               image_ids=model_data['image_ids'][pos],vectors=model_data['vectors'][pos])
                initial,a,_ = stage_a(SALAMANDER,'mixed',frame,local,cal,80,reciprocal_weight=.25,primary_root=tmp,feature_root=tmp)
                raw_embed = arrays['raw'][sub]
                c = stage_c_salamander(frame,a,raw_embed,local)
                f = regions.stage_e(frame,c,cosine(raw_embed),{k:v[sub] for k,v in arrays.items() if k!='raw'},cls)
                result = pd.DataFrame(dict(A_HDBSCAN=initial.astype(str),A=a.astype(str),C=c.astype(str),F=f.astype(str)),index=query)
                available = ordered[ordered.split.eq('train') & ~ordered.index.isin(query)]
                with patch.object(overlap,'DEST',DEST):
                    densities,_ = overlap.compute(role,'mixed',query,result.A_HDBSCAN,available,ordered,vectors,counts,cal,tmp)
            with patch.object(post,'DEST',DEST):
                result['spots'] = post.veto(data,raw,result.F,role,[])
            with patch.object(reg,'DEST',DEST):
                result['visual49'] = reg.apply(r,sim,result.spots,model,cut)
            result['pattern63'] = transfer.pattern_parent(result.visual49,pattern_ids,features,pattern,floor)
            result['density107'] = post.repeat_split(densities,result.pattern63,rows,raw)
            result.to_csv(path)
            atomic_npz(shared.path,counts=shared.cache)
            print(role,len(query),result.density107.nunique(),flush=True)
    pd.concat(paths).to_csv(DEST/'panels.csv.gz')


if __name__=='__main__':
    build()
