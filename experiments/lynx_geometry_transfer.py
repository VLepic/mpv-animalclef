"""Rebuild the competition clustering on two disjoint sets of lynx individuals."""
import hashlib

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import OUT
from experiments.lynx_flank_gallery import Banks, best
from experiments.lynx_flank_tokens import DEST as GALLERY
from experiments.lynx_shadow_parent import (
    DEST as OLD, Subset, feature_files, final_stage, hardnet_bank, partitions, seed_counts,
)

DEST = OUT / '116_lynx_geometry_transfer'
ROLES = ('panel_a', 'panel_b')
COUNTS = {'left':203, 'right':214, 'front':18, 'back':18, 'unknown':7}


def samples(meta, views):
    dev = pd.read_csv(OUT/'87_lynx_merge_compatibility/dev_photos.csv')
    eligible = meta[meta.dataset.eq(LYNX) & meta.split.eq('train') & meta.role.ne('gallery')
                    & ~meta.identity.isin(dev.identity)]
    assert len(eligible) == 1122
    counts = eligible.groupby(['identity','orientation']).size().unstack(fill_value=0)[list(COUNTS)]
    rng = np.random.default_rng(116)
    target = np.array(list(COUNTS.values()))
    for attempt in range(1,100001):
        sides = np.array_split(rng.permutation(len(counts)),2)
        if all((counts.iloc[idx].sum().to_numpy() >= target).all() for idx in sides):
            break
    else:
        raise ValueError('Could not satisfy photo counts on separate individuals')
    old = pd.read_csv(OLD/'panel_photos.csv',dtype={'image_id':str})
    panels = {}
    inventory = []
    for role,idx in zip(ROLES,sides,strict=True):
        available = eligible[eligible.identity.isin(counts.index[idx])]
        keys = np.concatenate([rng.choice(available.loc[available.orientation.eq(view),'image_id'],
                                          n,replace=False) for view,n in COUNTS.items()])
        rows = available[available.image_id.isin(keys)].sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
        assert rows.orientation.value_counts().to_dict()==COUNTS
        panels[role] = rows
        known = rows.identity.isin(views['gallery'].identity)
        inventory.append(dict(role=role,split_attempt=attempt,photos=len(rows),individuals=rows.identity.nunique(),
                              photos_in_84=int(rows.image_id.isin(old.image_id).sum()),
                              individuals_in_encoder_gallery=rows.loc[known,'identity'].nunique(),photo_known=int(known.sum())))
    a,b = panels.values()
    assert set(a.identity).isdisjoint(b.identity) and set(a.image_id).isdisjoint(b.image_id)
    pd.concat([frame.assign(panel=role) for role,frame in panels.items()]).to_csv(DEST/'panels.csv',index=False)
    pd.DataFrame(inventory).to_csv(DEST/'inventory.csv',index=False)
    return panels


def reuse_counts(pool, ids, old):
    tag = hashlib.sha256(','.join(old.image_id).encode()).hexdigest()[:12]
    suffix = '_mirror' if pool.flip else ''
    path = OLD/'counts'/LYNX/f'mixed_512_{tag}{suffix}.npz'
    with np.load(path) as stored:
        counts = stored['counts']
    assert counts.shape==(len(old),len(old))
    a,b = np.where(counts>=0)
    pos = ids.get_indexer(old.image_id)
    keep = (pos[a]>=0)&(pos[b]>=0)
    a,b = a[keep],b[keep]
    i,j = pos[a],pos[b]
    if not pool.flip:
        i,j = np.minimum(i,j),np.maximum(i,j)
    pool.cache[i,j] = counts[a,b]


def planned(base,banks,models):
    one = base.map(base.value_counts()).eq(1)
    features = banks.features(base.index[one],base.index[~one],base).assign(episode=0)
    votes = {}
    for name in ('multi','fur'):
        model,cut = models[name]
        top = best(features,model,name).set_index('query')
        votes[name] = top.candidate.where(top.support & top.score.ge(cut))
    agreed = votes['multi'].dropna()
    agreed = agreed[agreed.eq(votes['fur'].reindex(agreed.index))]
    result = base.copy()
    result.loc[agreed.index] = agreed
    return result


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(37)
    meta,_,all_views = splits()
    views = all_views[LYNX]
    panels = samples(meta,views)
    both = pd.concat(panels.values()).sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
    old = pd.read_csv(OLD/'panel_photos.csv',dtype={'image_id':str})
    ids = pd.Index(both.image_id)
    assert ids.is_unique
    if not all((DEST/f'{role}_parent.csv').exists() for role in ROLES):
        calibration = fit_calibrations(LYNX,views['gallery'],LocalEvidence(LYNX,'gallery',calibration_rows(views['gallery']),512))
        feature_files({'mixed':both,**panels},DEST)
        pools = [LocalEvidence(LYNX,'mixed',both,512,flip=flag,destination=DEST) for flag in (False,True)]
        for pool in pools:
            seed_counts(pool,ids,views['holdout'])
            reuse_counts(pool,ids,old)
        with hardnet_bank(both,DEST) as bank:
            assert bank['image_ids'].tolist()==both.image_id.tolist()
            for role,rows in panels.items():
                local,mirror = [Subset(p,ids.get_indexer(rows.image_id)) for p in pools]
                parts = partitions(role,rows,local,mirror,calibration,DEST)
                parts['final'] = final_stage(role,rows,parts['F'],local,bank,DEST)
                pd.DataFrame(parts,index=pd.Index(rows.image_id,name='image_id')).to_csv(DEST/f'{role}_parent.csv')
                print(role,len(set(parts['final'])),'groups',flush=True)
    banks = Banks()
    models = joblib.load(GALLERY/'calibrated_models.joblib')
    check = pd.read_csv(OLD/'test_predictions.csv',dtype={'base':str,'anonymous_agreement':str}).set_index('image_id')
    assert planned(check.base,banks,models).equals(check.anonymous_agreement)
    for role,rows in panels.items():
        base = pd.read_csv(DEST/f'{role}_parent.csv',dtype={'final':str}).set_index('image_id').final
        assert list(base.index)==list(rows.image_id.astype(int))
        pd.DataFrame({'parent':base,'planned':planned(base,banks,models)}).to_csv(DEST/f'{role}_bases.csv')


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
