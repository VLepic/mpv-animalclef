"""Recluster two prospectively sampled, mixed 946-photo lynx populations."""
import json
from unittest.mock import patch

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage,fcluster
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import atomic_npz, LYNX, OUTPUT, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import lynx_verified_small_merges as frozen
from experiments.graphs import META,OUT
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_geometry_transfer import planned
from experiments.lynx_markov_flow import probability
from experiments.lynx_mixed_neighbours import gather,samples
from experiments.lynx_shadow_parent import Subset,final_stage,partitions
from experiments.lynx_verified_small_merges import BODY,MIX,SPATIAL

DEST=OUT/'189_lynx_merge_ari_transfer'
NAMES=('new_a','new_b')


def sample(full):
    rng=np.random.default_rng(189)
    lab=full[full.identity.notna()]
    counts=lab.groupby('identity').size()
    ties={a:rng.random() for a in counts.index}
    buckets=[[],[]]
    mass=[0,0]
    for animal in sorted(counts.index,key=lambda a:(-counts[a],ties[a])):
        k=int(np.argmin(mass))
        buckets[k].append(animal)
        mass[k]+=counts[animal]
    test=full[full.identity.isna()]
    order=rng.permutation(len(test))
    contexts=(test.iloc[order[:526]],test.iloc[order[-526:]])
    output={}
    for name,animals,context in zip(NAMES,buckets,contexts,strict=True):
        known=lab[lab.identity.isin(animals)]
        subset=known.iloc[rng.choice(len(known),420,replace=False)]
        f=pd.concat([subset,context]).sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
        assert f.image_id.is_unique and len(f)==946 and f.identity.notna().sum()==420
        output[name]=f
    assert set(output['new_a'].identity.dropna()).isdisjoint(output['new_b'].identity.dropna())
    return output


def frozen_banks():
    with np.load(BODY/'vectors.npz') as data:
        raw=dict(data)
    bank=(pd.Index(raw.pop('ids')),raw)
    models=joblib.load(BODY/'pair_models.joblib')
    with np.load(SPATIAL/'spatial.npz') as data:
        v=data['body'].astype('f')
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        spatial=(pd.Index(data['ids']),data['mass'].sum(axis=1)>0,v)
    return bank,models,spatial


def assess(name, bank, models, spatial):
    f=pd.read_csv(DEST/f'{name}_parents.csv').set_index('image_id')
    local=pd.read_csv(DEST/f'{name}_local_pairs.csv')
    # Only the input population differs. Use the actual 185 code and serialized model.
    with patch.object(frozen,'original',return_value=f.parent63),patch.object(frozen,'inputs',return_value=(f.parent84,f.parent135,local)):
        pop=frozen.Panel(name,bank,models,spatial)
    model=joblib.load(frozen.DEST/'group_model.joblib')
    pop.assign(model['classifier'],model['features'])
    pop.rows.assign(panel=name).to_csv(DEST/f'{name}_proposals.csv.gz',index=False)
    cuts=json.loads((frozen.DEST/'cuts.json').read_text())
    output=f.copy()
    for mode in ('main','strict'):
        chosen=pop.select(mode,cuts[mode])
        pred,_=pop.changes(chosen)
        output[mode]=pred
    output.to_csv(DEST/f'{name}_predictions.csv')


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cv2.setRNGSeed(37)
    _,_,views=splits()
    test=views[LYNX]['test'].copy()
    test['identity']=pd.NA
    full,_=samples(test)
    panels=sample(full)
    pd.concat([f.assign(panel=k) for k,f in panels.items()]).to_csv(DEST/'new_panels.csv.gz',index=False)
    full_ids=pd.Index(full.image_id)
    bank,models,spatial=frozen_banks()
    if not all((DEST/f'{name}_parents.csv').exists() for name in NAMES):
        banks=Banks()
        voters=joblib.load(OUT/'83_lynx_flank_gallery/calibrated_models.joblib')
        for kind in ('dino','miew_ft'):
            with (np.load(OUT/f'116_lynx_geometry_transfer/embeddings/{LYNX}/mixed_{kind}.npz') as lab,
                  np.load(OUTPUT/f'embeddings/{LYNX}/test_{kind}.npz') as unknown):
                vectors=gather([lab,unknown],full_ids,'vectors')
            for name,rows in panels.items():
                dest=DEST/f'embeddings/{LYNX}/{name}_{kind}.npz'
                if not dest.exists():
                    atomic_npz(dest,image_ids=rows.image_id.to_numpy(dtype=str),vectors=vectors[full_ids.get_indexer(rows.image_id)])
        pools=[]
        for mirrored in (False,True):
            # Immutable, already extracted SIFT bank in 164. Write new counts only to 189.
            ev=LocalEvidence(LYNX,'mixed',full,512,flip=mirrored,destination=MIX)
            assert ev.path.is_file()
            ev.path=DEST/'counts'/LYNX/ev.path.name
            if ev.path.exists():
                with np.load(ev.path) as data:
                    ev.cache[:]=data['counts']
            pools.append(ev)
        gallery=views[LYNX]['gallery']
        eg=LocalEvidence(LYNX,'gallery',calibration_rows(gallery),512)
        eg.path=DEST/'counts'/LYNX/eg.path.name
        cal=fit_calibrations(LYNX,gallery,eg)
        with np.load(MIX/'hardnet_body.npz') as patchbank:
            assert np.array_equal(full.image_id,patchbank['image_ids'])
            for name,rows in panels.items():
                if (DEST/f'{name}_parents.csv').exists():
                    continue
                print('recluster',name,flush=True)
                pos=full_ids.get_indexer(rows.image_id)
                assert pos.min()>=0
                direct,mirror=[Subset(v,pos) for v in pools]
                stage=partitions(name,rows,direct,mirror,cal,DEST)
                stage['parent63']=final_stage(name,rows,stage['F'],direct,patchbank,DEST)
                f=pd.DataFrame(stage,index=pd.Index(rows.image_id.astype(int),name='image_id'))
                f['parent84']=planned(f.parent63.astype(str),banks,voters)
                p=probability(f.parent84,*bank,models)
                f['parent135']=fcluster(linkage(1-p,method='average'),.7,criterion='distance')
                f.to_csv(DEST/f'{name}_parents.csv')
    for name in NAMES:
        assess(name,bank,models,spatial)
        print('predicted',name,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
