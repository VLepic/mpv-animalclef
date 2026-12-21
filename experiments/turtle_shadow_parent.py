"""Reproduce the competition turtle pipeline on two new identity-disjoint seasons."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet
from sklearn.preprocessing import normalize

from experiments.hsu_reproduction.data import OUTPUT, TURTLE, atomic_npz, splits
from experiments.hsu_reproduction.features import Miew, embed, load_global
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.refine import flip_similarity, stage_c_turtle, stage_f_turtle
from experiments.hsu_reproduction.stage_a import embeddings, fit_calibrations, stage_a
from experiments.lynx_patch_matching.run import describe, merge, pair_scores
from experiments import graphs
from experiments.lora_evaluate import correct
from experiments.turtle_head_crops import PANELS
from experiments.turtle_seasons import DEST as SEASONS, PARENT

DEST=graphs.OUT/'75_turtle_unseen_seasons'
LORA=graphs.OUT/'60_species_lora/turtle'


def new_panels():
    rows=graphs.META[graphs.META.dataset.eq(TURTLE)].copy()
    year=pd.to_datetime(rows.date).dt.year
    blocked=set(rows.loc[rows.role.eq('gallery'),'identity'])
    for role in ('train','tune','holdout'):
        blocked.update(pd.read_csv(PANELS/role/'images.csv').identity)
    pool=rows[rows.identity.notna() & ~rows.identity.isin(blocked)]
    older=pool[year.loc[pool.index].between(2019,2020)]
    later=pool[year.loc[pool.index].between(2021,2022)]
    counts=pd.concat([older.identity.value_counts().rename('a'),later.identity.value_counts().rename('b')],axis=1)
    owned=set(older.identity)-set(later.identity)
    overlap=counts.dropna().sort_index()
    for name in (overlap.a/overlap.b).sort_values(ascending=False,kind='stable').index:
        if older.identity.isin(owned).sum()>=500:break
        owned.add(name)
    sets={'2019_20':older[older.identity.isin(owned)],'2021_22':later[~later.identity.isin(owned)]}
    out={}
    for role,group in sets.items():
        frame=group.sample(n=500,random_state=75).sort_index().reset_index()
        frame.image_id=frame.image_id.astype(str)
        frame['orientation']=''
        frame[['image_id','date','identity']].to_csv(DEST/f'{role}_photos.csv',index=False)
        out[role]=frame
    assert set(out['2019_20'].identity).isdisjoint(out['2021_22'].identity)
    return out


def prepare(panels,destination=DEST):
    with np.load(SEASONS/'dino.npz') as data:
        index=pd.Index(data['image_id'].astype(str))
        for role,rows in panels.items():
            idx=index.get_indexer(rows.image_id)
            assert (idx>=0).all()
            atomic_npz(destination/'embeddings'/TURTLE/f'{role}_dino.npz',image_ids=rows.image_id.to_numpy(dtype=str),vectors=data['vectors'][idx])
    model=load_global('mega').cuda().eval()
    for role,rows in panels.items():
        embed('mega',model,rows,TURTLE,role,384,destination=destination)
    del model
    model=Miew().cuda().eval()
    model.load_state_dict(torch.load(OUTPUT/'weights'/f'{TURTLE}.pt',weights_only=True),strict=False)
    for role,rows in panels.items():
        for flip in (False,True):
            name='miew_ft_flip' if flip else 'miew_ft'
            embed(name,model,rows,TURTLE,role,440,flip=flip,destination=destination)


def hsu(rows,role,cal,source=DEST):
    local=LocalEvidence(TURTLE,role,rows,512,destination=source)
    _,initial,_=stage_a(TURTLE,role,rows,local,cal,80,skip_representatives=True,
                        primary_root=source,feature_root=source)
    original=embeddings(TURTLE,role,'miew_ft',rows,destination=source)
    flipped=embeddings(TURTLE,role,'miew_ft_flip',rows,destination=source)
    sim=flip_similarity(original,flipped)
    c=stage_c_turtle(initial,original,sim,local)
    f=stage_f_turtle(rows,c,sim,local)
    return pd.DataFrame(dict(image_id=rows.image_id,A=initial,C=c,F=f))


def body_scores(rows,role,source=DEST):
    from experiments.salamander_turtle_patches.run import SEG, get_inputs
    records={r['image_id']:r for r in json.loads((SEG[TURTLE]/'records.json').read_text())}
    features,_=get_inputs(TURTLE,rows,records)
    descriptors=describe(HardNet().cuda().eval(),features,rows,0)
    vectors=normalize(embeddings(TURTLE,role,'miew_ft',rows,destination=source))
    sim=vectors@vectors.T
    np.fill_diagonal(sim,-np.inf)
    top=np.zeros(sim.shape,bool)
    np.put_along_axis(top,np.argsort(-sim,kind='stable',axis=1)[:,:12],True,axis=1)
    i,j=np.where(np.triu(top|top.T,1))
    values=pair_scores(features,descriptors,zip(i,j,[None]*len(i),strict=True))
    return pd.DataFrame(dict(i=i,j=j,patch6=values))


def finalize(rows,part,scores):
    p=part.copy()
    before=np.array([f'cluster_{TURTLE}_hsu_{k}' for k in p.F],dtype=object)
    threshold=np.nextafter(4.,np.inf)
    p['hardnet1']=merge(before,scores,'patch6',threshold)
    p['hardnet2']=merge(p.hardnet1.to_numpy(),scores,'patch6',threshold)
    rule=json.loads((LORA/'thresholds.json').read_text())['adapted']['correction']
    with np.load(LORA/'vectors.npz') as data:
        pos=pd.Index(data['image_id'].astype(str)).get_indexer(rows.image_id)
        assert (pos>=0).all()
        vec=normalize(data['adapted'][pos])
    p['base']=correct(vec@vec.T,np.full(len(rows),''),p.hardnet2.to_numpy(),rule)
    return p


def verify(test):
    with np.load(OUTPUT/'combined_k80_p512/partitions'/f'{TURTLE}_test.npz') as data:
        assert data['image_ids'].tolist()==test.image_id.tolist()
        p=pd.DataFrame(dict(image_id=test.image_id,F=data['F']))
    scores=pd.read_csv(PANELS/'test/scores.csv')
    assert np.array_equal(test.image_id.to_numpy()[scores.i],scores.image_a.astype(str))
    assert np.array_equal(test.image_id.to_numpy()[scores.j],scores.image_b.astype(str))
    predicted=finalize(test,p,scores)
    prior=pd.read_csv(PARENT,dtype=str).set_index('image_id').loc[test.image_id,'cluster'].to_numpy()
    base=predicted.base.to_numpy()
    assert np.array_equal(base[:,None]==base,prior[:,None]==prior)
    predicted.to_csv(DEST/'test_parent.csv',index=False)
    print('verified all 124750 turtle pair decisions',flush=True)


def verify_hsu(test,cal):
    seen=hsu(test,'test',cal,source=OUTPUT)
    report={'test_images':len(test),'submission_ref':59704689,'final_pairs_checked':len(test)*(len(test)-1)//2}
    with np.load(OUTPUT/'combined_k80_p512/partitions'/f'{TURTLE}_test.npz') as data:
        for stage in ('A','C','F'):
            actual=seen[stage].to_numpy()
            old=data[stage]
            assert np.array_equal(actual[:,None]==actual,old[:,None]==old)
            report[stage+'_exact_partition']=True
    (DEST/'test_reproduction.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(39)
    torch.set_num_threads(2)
    _,_,views=splits()
    verify(views[TURTLE]['test'])
    panels=new_panels()
    prepare(panels)
    gallery=views[TURTLE]['gallery']
    cal=fit_calibrations(TURTLE,gallery,LocalEvidence(TURTLE,'gallery',calibration_rows(gallery),512))
    verify_hsu(views[TURTLE]['test'],cal)
    for role,rows in panels.items():
        fpath=DEST/f'{role}_hsu.csv'
        if fpath.exists():
            part=pd.read_csv(fpath,dtype={'image_id':str})
            assert np.array_equal(part.image_id,rows.image_id)
        else:
            part=hsu(rows,role,cal)
            part.to_csv(fpath,index=False)
        scores=body_scores(rows,role)
        scores.to_csv(DEST/f'{role}_body.csv',index=False)
        finalize(rows,part,scores).to_csv(DEST/f'{role}_parent.csv',index=False)
        print('parent ready',role,flush=True)


if __name__=='__main__':main()
