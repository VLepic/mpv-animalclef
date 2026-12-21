"""Rebuild the lynx competition pipeline for two identity-disjoint development sets."""
import cv2
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX,splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import graphs
from experiments.lynx_shadow_parent import Subset,feature_files,final_stage,hardnet_bank,partitions

DEST=graphs.OUT/'87_lynx_merge_compatibility'


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(37)
    torch.set_num_threads(2)
    meta,_,all_views=splits()
    views=all_views[LYNX]
    original=views['gallery']
    calibration=fit_calibrations(LYNX,original,LocalEvidence(LYNX,'gallery',calibration_rows(original),512))
    split=pd.read_csv(graphs.ROOT/'experiments/lynx_pair_verifier/split.csv')
    panels={}
    for role in ('train','cal'):
        labels=split.loc[split.partition.eq(role)].identity
        panels[role]=meta[meta.dataset.eq(LYNX)&meta.identity.isin(labels)].reset_index(drop=True)
    both=pd.concat(panels.values()).sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
    holdout=pd.read_csv(graphs.OUT/'84_lynx_full_panel/panel_photos.csv')
    assert set(both.identity).isdisjoint(holdout.identity)
    assert set(panels['train'].identity).isdisjoint(panels['cal'].identity)
    ids=pd.Index(both.image_id)
    assert ids.is_unique and len(ids)==1089
    feature_files({'mixed':both,**panels},DEST)
    both.assign(development_set=np.where(both.identity.isin(panels['train'].identity),'train','cal')).to_csv(
        DEST/'dev_photos.csv',index=False)
    pools=[LocalEvidence(LYNX,'mixed',both,512,flip=f,destination=DEST) for f in (False,True)]
    with hardnet_bank(both,DEST) as bank:
        assert bank['image_ids'].tolist()==both.image_id.tolist()
        for role,rows in panels.items():
            path=DEST/f'{role}_parent.csv'
            pos=ids.get_indexer(rows.image_id)
            assert (np.diff(pos)>0).all()
            local,mirror=(Subset(p,pos) for p in pools)
            parts=partitions(role,rows,local,mirror,calibration,DEST)
            parts['final']=final_stage(role,rows,parts['F'],local,bank,DEST)
            pd.DataFrame(parts,index=pd.Index(rows.image_id,name='image_id')).to_csv(path)
            print(role,len(rows),'groups',len(set(parts['final'])),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
