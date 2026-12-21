"""Reproduce the fixed season experiment on 500 additional photos with at most five per turtle."""
import cv2
import numpy as np
import pandas as pd
import torch

from experiments import graphs, turtle_shadow_parent as parent, turtle_shadow_eval as season
from experiments.turtle_parent import evaluate

DEST=graphs.OUT/'76_turtle_sparse'


def sample():
    rows=graphs.META[graphs.META.dataset.eq(parent.TURTLE)].copy()
    seen=set()
    for role in ('train','tune','holdout'):
        seen.update(pd.read_csv(parent.PANELS/role/'images.csv').image_id)
    for role in ('2019_20','2021_22'):
        seen.update(pd.read_csv(parent.DEST/f'{role}_photos.csv').image_id)
    pool=rows[rows.split.eq('train') & ~rows.role.eq('gallery') & ~rows.index.isin(seen) & pd.to_datetime(rows.date).dt.year.between(2019,2022)]
    rng=np.random.default_rng(76)
    lists=[]
    for _,g in pool.groupby('identity',sort=True):
        shuffle=g.iloc[rng.permutation(len(g))]
        first=~shuffle.date.duplicated()
        lists.append(np.r_[shuffle.index[first],shuffle.index[~first]][:5])
    selected=[]
    for rank in range(5):
        layer=np.array([group[rank] for group in lists if len(group)>rank])
        selected.extend(rng.permutation(layer)[:500-len(selected)].tolist())
    frame=rows.loc[sorted(selected)].reset_index()
    assert len(frame)==500 and frame.identity.value_counts().max()<=5 and frame.image_id.is_unique
    frame['known']=frame.identity.isin(rows.loc[rows.role.eq('gallery'),'identity'])
    frame[['image_id','date','identity','known']].to_csv(DEST/'sparse_photos.csv',index=False)
    frame.image_id=frame.image_id.astype(str)
    frame['orientation']=''
    return frame


def measure(rows,p):
    with np.load(DEST/'sparse_season.npz') as data:
        ids=pd.Index(data['image_id'],name='image_id')
        visual,calendar,prob=[data[k] for k in ('image','calendar','prob')]
    p=p.copy()
    p.index=pd.Index(p.image_id.astype(int))
    base=p.loc[ids].base.astype(str)
    truth=graphs.META.loc[ids].identity
    known=rows.set_index(rows.image_id.astype(int)).loc[ids].known
    result={'base':base,'image':pd.Series(visual,index=ids),'calendar':pd.Series(calendar,index=ids)}
    for method,strict in [('majority',False),('independent',True)]:
        result[method],merges=season.combine(base,visual,calendar,prob,strict)
        merges.to_csv(DEST/f'{method}_merges.csv',index=False)
    out=[]
    for part,chosen in [('all',ids),('known',ids[known]),('new',ids[~known])]:
        for name,pred in result.items():
            out.append(dict(method=name,**evaluate(part,0,base.loc[chosen],pred.loc[chosen],truth.loc[chosen])))
    pd.DataFrame(result).to_csv(DEST/'sparse_groups.csv')
    table=pd.DataFrame(out)
    table.to_csv(DEST/'evaluation.csv',index=False)
    print(table[['era','method','ari','delta','added','correct_added','min_leave_one_id']].to_string(index=False),flush=True)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(2)
    rows=sample()
    season.prepare((DEST,{'sparse':pd.Index(rows.image_id.astype(int))}))
    parent.prepare({'sparse':rows},destination=DEST)
    _,_,v=parent.splits()
    gallery=v[parent.TURTLE]['gallery']
    calibration=parent.LocalEvidence(parent.TURTLE,'gallery',parent.calibration_rows(gallery),512)
    cal=parent.fit_calibrations(parent.TURTLE,gallery,calibration)
    stages=parent.hsu(rows,'sparse',cal,source=DEST)
    scores=parent.body_scores(rows,'sparse',source=DEST)
    scores.to_csv(DEST/'body_scores.csv',index=False)
    p=parent.finalize(rows,stages,scores)
    p.to_csv(DEST/'sparse_parent.csv',index=False)
    measure(rows,p)


if __name__=='__main__':main()
