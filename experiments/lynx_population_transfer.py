"""Rebuild two population-capped lynx panels and test the locked full-partition model."""
import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster,linkage
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX,splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import META,OUT
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_flank_tokens import DEST as VOTES
from experiments.lynx_geometry_transfer import planned,reuse_counts
from experiments.lynx_masked_miew import DEST as MODEL
from experiments.lynx_masked_partition import INPUTS,columns,make_pairs,partition
from experiments.lynx_shadow_parent import Subset,feature_files,final_stage,hardnet_bank,partitions,seed_counts
from experiments.pattern_clusters import audit

DEST = OUT/'136_lynx_population_transfer'
ROLES = ['full_capped','balanced']


def sample(meta):
    old = pd.read_csv(OUT/'87_lynx_merge_compatibility/dev_photos.csv')
    avail = meta[meta.dataset.eq(LYNX)&meta.split.eq('train')&meta.role.ne('gallery')&~meta.identity.isin(old.identity)]
    assert len(avail)==1122
    panels = {}
    rng = np.random.default_rng(136)
    for role,cap,n in [('full_capped',120,946),('balanced',20,519)]:
        picks = np.concatenate([rng.choice(g.index,min(cap,len(g)),replace=False) for _,g in avail.groupby('identity')])
        take = rng.choice(picks,n,replace=False)
        frame = avail.loc[take].sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
        assert frame.identity.value_counts().max()<=cap
        panels[role] = frame
    return panels


def reuse_transfer(pool,idx):
    root = OUT/'116_lynx_geometry_transfer'
    tab = pd.read_csv(root/'panels.csv',dtype={'image_id':str}).sort_values('image_id',key=lambda s:s.astype(int))
    source = tab.image_id
    tag = hashlib.sha256(','.join(source).encode()).hexdigest()[:12]
    path = root/'counts'/LYNX/f'mixed_512_{tag}{"_mirror" if pool.flip else ""}.npz'
    with np.load(path) as old:
        counts = old['counts']
    ix = idx.get_indexer(source)
    l,r = np.where(counts>=0)
    keep = (ix[l]>=0)&(ix[r]>=0)
    a,b = ix[l[keep]],ix[r[keep]]
    if not pool.flip:
        a,b = np.minimum(a,b),np.maximum(a,b)
    pool.cache[a,b] = counts[l[keep],r[keep]]


def parents(panels,views):
    both = pd.concat(panels.values()).drop_duplicates('image_id').sort_values('image_id',key=lambda s:s.astype(int)).reset_index(drop=True)
    ids = pd.Index(both.image_id)
    if not all((DEST/f'{r}_parent.csv').is_file() for r in ROLES):
        cal = fit_calibrations(LYNX,views['gallery'],LocalEvidence(LYNX,'gallery',calibration_rows(views['gallery']),512))
        feature_files({'mixed':both,**panels},DEST)
        original = pd.read_csv(OUT/'84_lynx_full_panel/panel_photos.csv',dtype={'image_id':str})
        pools = []
        for flip in (False,True):
            print('evidence',flip,flush=True)
            bank = LocalEvidence(LYNX,'mixed',both,512,flip=flip,destination=DEST)
            seed_counts(bank,ids,views['holdout'])
            reuse_counts(bank,ids,original)
            reuse_transfer(bank,ids)
            pools.append(bank)
        with hardnet_bank(both,DEST) as patch:
            for role,rows in panels.items():
                p = DEST/f'{role}_parent.csv'
                if p.exists():
                    continue
                local,mirror = [Subset(b,ids.get_indexer(rows.image_id)) for b in pools]
                stages = partitions(role,rows,local,mirror,cal,DEST)
                stages['final'] = final_stage(role,rows,stages['F'],local,patch,DEST)
                pd.DataFrame(stages,index=pd.Index(rows.image_id,name='image_id')).to_csv(p)
                print(role,len(set(stages['final'])),'initial parent complete',flush=True)
    gallery = Banks()
    voters = joblib.load(VOTES/'calibrated_models.joblib')
    result = {}
    for role in ROLES:
        before = pd.read_csv(DEST/f'{role}_parent.csv',dtype={'final':str}).set_index('image_id').final
        assert np.array_equal(before.index,panels[role].image_id.astype(int))
        result[role] = planned(before,gallery,voters)
    return result


def subsample(role,t,base,pred):
    rng = np.random.default_rng(136)
    animals = np.unique(t)
    take = round(.7*len(animals))
    rows = []
    for i in range(400):
        names = rng.choice(animals,take,replace=False)
        keep = np.isin(t,names)
        ari = adjusted_rand_score(t[keep],pred[keep])
        delta = ari-adjusted_rand_score(t[keep],base[keep])
        rows.append(dict(role=role,replicate=i,individuals=take,photos=int(keep.sum()),ari=ari,delta=delta))
    return rows


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(37)
    meta,_,all_views = splits()
    panes = sample(meta)
    pd.concat([r.assign(panel=k) for k,r in panes.items()]).to_csv(DEST/'panels.csv',index=False)
    initial = parents(panes,all_views[LYNX])
    with np.load(MODEL/'vectors.npz') as data:
        features = dict(data)
    ids = pd.Index(features.pop('ids'))
    limits = json.loads((MODEL/'choices.json').read_text())
    models = joblib.load(MODEL/'pair_models.joblib')
    measures,stress,inventory = [],[],[]
    old = pd.read_csv(MODEL/'mixed_predictions.csv').image_id
    for role,base in initial.items():
        frame,valid = make_pairs(base,ids,features)
        codes = pd.factorize(base)[0]
        y = META.identity.loc[base.index].to_numpy()
        inventory.append(dict(role=role,photos=len(base),identities=len(np.unique(y)),new_vs_full=int((~base.index.isin(old)).sum()),
                              max_identity=int(pd.Series(y).value_counts().max()),outside_gallery=int((~META.loc[base.index,'known_in_gallery']).sum())))
        prior = models['whole'].predict_proba(frame[columns('whole')])[:,1]
        output = base.to_frame('before')
        for name in INPUTS:
            score = prior.copy()
            if name!='whole':
                score[valid] = models[name].predict_proba(frame.loc[valid,columns(name)])[:,1]
            mode,cut = limits[name]['mode'],limits[name]['cut']
            pred = codes if mode=='parent' else partition(codes,fcluster(linkage(1-score,method='average'),1-cut,criterion='distance'),mode)
            output[name] = pred
            info = audit(codes,pred,y)
            info['base_ari'] = adjusted_rand_score(y,codes)
            info['delta'] = info['ari']-info['base_ari']
            measures.append(dict(role=role,method=name,**info))
            if name=='adapted':
                stress.extend(subsample(role,y,codes,pred))
        output.to_csv(DEST/f'{role}_predictions.csv')
    for role in ('mixed','unseen','familiar','extra','holdout','panel_a','panel_b'):
        table = pd.read_csv(MODEL/f'{role}_predictions.csv').set_index('image_id')
        stress.extend(subsample(role,META.identity.loc[table.index].to_numpy(),table.before.to_numpy(),table.adapted.to_numpy()))
    stats = pd.DataFrame(measures)
    stress = pd.DataFrame(stress)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(inventory).to_csv(DEST/'inventory.csv',index=False)
    stress.to_csv(DEST/'subsampling.csv.gz',index=False)
    distribution = stress.groupby('role').delta.agg(median='median',q05=lambda x:x.quantile(.05),q95=lambda x:x.quantile(.95),positive=lambda x:(x>0).mean())
    distribution.to_csv(DEST/'sensitivity.csv')
    adapted = stats[stats.method.eq('adapted')].set_index('role')
    fraction = (adapted.added+adapted.removed)/np.array([len(initial[k])*(len(initial[k])-1)/2 for k in adapted.index])
    test = json.loads((MODEL/'decision.json').read_text())['adapted']
    decision = bool(test['passes'] and adapted.delta.min()>0 and distribution.loc[ROLES,'median'].min()>0 and test['test_changed_fraction']<=max(fraction.max(),test['largest_local_changed_fraction']))
    (DEST/'decision.json').write_text(json.dumps(dict(queue_candidate=decision,local_max_change_fraction=float(fraction.max()),test_change_fraction=test['test_changed_fraction']),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=3,user_api='blas'):
        main()
