"""Recluster each salamander view and preserve the parent's existing cross-view links."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import SALAMANDER,splits as hsu_splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import META,OUT
from experiments.local_reference import load
from experiments.lynx_masked_partition import partition
from experiments.pattern_clusters import audit
from experiments.salamander_expanded_density import bank
from experiments.salamander_gallery_panels import density
from experiments.salamander_masked_miew import DEST as BODY,TRANSFER
from experiments.salamander_same_view import DEST,splits

IMAGE = ['whole','body']
SPOTS = ['spots','fraction']
SETS = {'image':IMAGE,'spots':SPOTS,'combined':IMAGE+SPOTS,'adapted':IMAGE+SPOTS+['adapted']}
CUTS = [.002,.005,.01,.02,.03,.05,.08,.12,.17,.23,.30,.38,.45,.5,.55,.62,.7,.78,.85,.9,.95,.97,.99]
VIEWS = ('top','right')


def calibration_parents(design):
    targets = {k:DEST/f'{k}_cal_parent.csv' for k in design}
    if not all(p.is_file() for p in targets.values()):
        rows = META[META.dataset.eq(SALAMANDER)].sort_index()
        models,evidence = bank(rows)
        evidence.path = DEST/'calibration_counts.npz'
        gallery = hsu_splits()[2][SALAMANDER]['gallery']
        cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
        with TemporaryDirectory() as work:
            for k,split in design.items():
                target = targets[k]
                if not target.is_file():
                    pred = density('cal',split['cal'].sort_values(),rows,models,evidence,cal,Path(work))
                    pred.rename('before').to_csv(target)
    return {k:pd.read_csv(p,dtype={'before':str}).set_index('image_id').before for k,p in targets.items()}


def label_sets(fold):
    if fold=='original':
        return pd.read_csv(OUT/'107_salamander_density_repeats/holdout_predictions.csv',dtype={'five':str}).set_index('image_id').five
    held = 'new0' if fold=='new1' else 'new1'
    return pd.read_csv(TRANSFER/f'{held}_predictions.csv',dtype={'pattern_medium':str}).set_index('image_id').pattern_medium


def feature_table(index,ids,matrices):
    a,b = np.triu_indices(len(index),1)
    pos = ids.get_indexer(index)
    assert (pos>=0).all()
    date = pd.to_datetime(META.date.loc[index]).to_numpy(dtype='datetime64[D]')
    ok = np.isfinite(date[a])&np.isfinite(date[b])
    day = np.where(ok,np.abs((date[a]-date[b]).astype(float)),0)
    frame = pd.DataFrame({'same_day':ok&(day==0),'log_days':np.log1p(day),'missing_day':~ok})
    for name,m in matrices.items():
        s = m[np.ix_(pos,pos)].copy()
        np.fill_diagonal(s,-np.inf)
        fifth = np.partition(s,-5,axis=1)[:,-5]
        frame[name] = s[a,b]
        frame[name+'_margin'] = s[a,b]-np.maximum(fifth[a],fifth[b])
    return frame


def select(tree,y):
    scored = [(adjusted_rand_score(y,fcluster(tree,1-c,criterion='distance')),c) for c in CUTS]
    return max(scored)[1]


def restore(base,local):
    orient = META.orientation.loc[base.index].to_numpy()
    a,b = np.triu_indices(len(base),1)
    old = base.to_numpy()
    maintain = (old[a]==old[b])&((orient[a]!=orient[b])|~np.isin(orient[a],VIEWS)|~np.isin(orient[b],VIEWS))
    l,r = local[a[maintain]],local[b[maintain]]
    graph = coo_matrix((np.ones(len(l)),(l,r)),shape=(local.max()+1,)*2)
    _,z = connected_components(graph,directed=False)
    return z[local]


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    design = splits()
    calibration = calibration_parents(design)
    rows,raw,all_features = load()
    ids = rows.index
    matrices = dict(spots=all_features[-2],fraction=all_features[-1])
    with np.load(BODY/'vectors.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for n in IMAGE:
            v = data[n][loc]
            matrices[n] = v@v.T
    with np.load(DEST/'adapted.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        adapted = {k:data[k][loc] for k in design}
    test = pd.read_csv(OUT/'107_salamander_density_repeats/test_predictions.csv',dtype={'five':str}).set_index('image_id').five
    saved = pd.read_csv(OUT/'107_salamander_density_repeats/mloci_deleni_potvrzene_opakovanym_shlukovanim.csv').set_index('image_id').cluster
    assert test.equals(saved.loc[test.index])
    ranks,scores,rules,settings = [],[],[],{}
    for fold,split in design.items():
        matrices['adapted'] = adapted[fold]@adapted[fold].T
        models,thresholds,modes = {},{},{}
        fit,cal,held = split['fit'],calibration[fold],label_sets(fold)
        assert set(cal.index)==set(split['cal']) and set(held.index)==set(split['eval'])
        for role,index,base in [('fit',fit,None),('cal',cal.index,cal),('eval',held.index,held),('test',test.index,test)]:
            parts = {k:np.arange(len(index)) for k in SETS}
            for view in VIEWS:
                i = np.flatnonzero(META.orientation.loc[index].eq(view).to_numpy())
                sub = index[i]
                y = META.identity.loc[sub].to_numpy()
                a,b = np.triu_indices(len(sub),1)
                f = feature_table(sub,ids,matrices)
                for name,kept in SETS.items():
                    cols = ['same_day','log_days','missing_day']+[c for v in kept for c in (v,v+'_margin')]
                    if role=='fit':
                        models[view,name] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(f[cols],y[a]==y[b])
                    s = models[view,name].predict_proba(f[cols])[:,1]
                    if role!='test':
                        ranks.append(dict(fold=fold,role=role,view=view,method=name,photos=len(sub),positives=int((y[a]==y[b]).sum()),ap=average_precision_score(y[a]==y[b],s)))
                    if role=='fit':
                        continue
                    tree = linkage(1-s,method='average')
                    if role=='cal':
                        thresholds[view,name] = select(tree,y)
                    pred = fcluster(tree,1-thresholds[view,name],criterion='distance')
                    _,representative,labels = np.unique(pred,return_index=True,return_inverse=True)
                    parts[name][i] = i[representative[labels]]
            if role=='fit':
                continue
            y = None if role=='test' else META.identity.loc[index].to_numpy()
            old = pd.factorize(base)[0]
            result = base.to_frame('before')
            for name in SETS:
                restored = restore(base,parts[name])
                options = {'parent':old,**{mode:partition(old,restored,mode) for mode in ('recluster','split','merge')}}
                if role=='cal':
                    choice = max(options,key=lambda k:adjusted_rand_score(y,options[k]))
                    modes[name] = choice
                for mode,pred in options.items():
                    if mode=='parent':
                        continue
                    info = audit(old,pred,y)
                    if y is not None:
                        info.update(base_ari=adjusted_rand_score(y,old),delta=info['ari']-adjusted_rand_score(y,old))
                    rules.append(dict(fold=fold,role=role,method=name,mode=mode,**info))
                pred = options[modes[name]]
                info = audit(old,pred,y)
                if y is not None:
                    info.update(base_ari=adjusted_rand_score(y,old),delta=info['ari']-adjusted_rand_score(y,old))
                    ng = ~META.known_in_gallery.loc[index].to_numpy(dtype=bool)
                    info['outside_delta'] = adjusted_rand_score(y[ng],pred[ng])-adjusted_rand_score(y[ng],old[ng])
                scores.append(dict(fold=fold,role=role,method=name,mode=modes[name],**info))
                result[name] = pred
            result.to_csv(DEST/f'{fold}_{role}_predictions.csv')
            print(fold,role,flush=True)
        settings[fold] = {k:dict(mode=modes[k],top=thresholds['top',k],right=thresholds['right',k]) for k in SETS}
    pd.DataFrame(ranks).to_csv(DEST/'retrieval.csv',index=False)
    pd.DataFrame(rules).to_csv(DEST/'all_modes.csv',index=False)
    stats = pd.DataFrame(scores)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(settings,indent=2)+'\n')
    d = stats[stats.role.eq('eval')].pivot(index='fold',columns='method',values='delta')
    decision = {k:dict(positive_all=bool(d[k].gt(0).all()),mean_delta=float(d[k].mean())) for k in SETS}
    decision['adapted']['gain_over_control'] = float((d.adapted-d.combined).mean())
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')


if __name__=='__main__':
    main()
