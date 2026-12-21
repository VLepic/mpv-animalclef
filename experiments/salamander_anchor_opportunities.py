"""Generate gallery-available held photos, reconstructing the original HSU density partition."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from experiments.hsu_reproduction.data import SALAMANDER,splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import META,OUT
from experiments.salamander_expanded_density import bank
from experiments.salamander_gallery_panels import density
from experiments.salamander_full_parent import disagreements
from experiments.visual_recaptures import DEST as SOURCE

DEST=OUT/'195_salamander_physical_anchor_splits'
STRESS=OUT/'150_salamander_density_stress'


def design():
    edges=pd.read_csv(SOURCE/'salamander_matches.csv')
    rows=META[META.dataset.eq(SALAMANDER)&META.split.eq('train')]
    inside=edges[edges.strict & edges.a.isin(rows.index) & edges.b.isin(rows.index)]
    keys=pd.Index(np.union1d(inside.a,inside.b))
    a,b=keys.get_indexer(inside.a),keys.get_indexer(inside.b)
    graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(keys),len(keys)))
    _,labels=connected_components(graph,directed=False)
    units=[keys[labels==v] for v in np.unique(labels)]
    free=rows.loc[rows.index.difference(keys)]
    for seed in range(6):
        rng=np.random.default_rng(195000+seed)
        query=pd.Index([rng.choice(unit) for unit in units])
        extra=[]
        for dorsal,limit in [(True,391),(False,298)]:
            candidates=free.index[free.orientation.eq('top')==dorsal]
            present=(rows.orientation.loc[query].eq('top')==dorsal).sum()
            extra.extend(rng.choice(candidates,limit-present,replace=False))
        chosen=pd.Index(np.sort(np.r_[query,extra].astype(int)),name='image_id')
        assert len(chosen)==len(chosen.unique())==689 and len(keys.intersection(chosen))==len(units)
        yield seed,chosen,query


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    rows=META[META.dataset.eq(SALAMANDER)].sort_index()
    models,evidence=bank(rows)
    with TemporaryDirectory(dir=DEST) as temp:
        work=Path(temp)
        evidence.path=work/'counts.npz'
        with np.load(STRESS/'counts.npz') as data:
            evidence.cache=data['counts']
        gallery=splits()[2][SALAMANDER]['gallery']
        cal=fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
        ref=pd.read_csv(STRESS/'uniform_0.csv').set_index('image_id').cluster
        replay=density('draw',ref.index,rows,models,evidence,cal,work)
        different=disagreements(replay,ref)
        assert different==0,different
        print('reference 150: 0 differences',flush=True)
        for seed,ids,query in design():
            labels=density('query',ids,rows,models,evidence,cal,work)
            pd.DataFrame({'density':labels,'forced':ids.isin(query)}).to_csv(DEST/f'physical_{seed}.csv')
            print(seed,len(query),labels.nunique(),flush=True)


if __name__=='__main__':
    main()
