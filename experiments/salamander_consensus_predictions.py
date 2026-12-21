"""Generate the partitions to be arbitrated in each extra development split."""
import json
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_same_partition as prior
from experiments.graphs import META
from experiments.salamander_full_parent import DEST as FULL
from experiments.salamander_consensus_training import DEST,designs

HELD = {'new0':'new1','new1':'new0','original':'holdout'}


def calibration_data():
    design,_ = designs()
    with patch.object(prior,'DEST',DEST):
        return prior.calibration_parents(design)


def make(fold, split, cal, ids, matrices):
    role = HELD[fold.split('_')[0]]
    held = pd.read_csv(FULL/f'{role}_stages.csv',dtype={'density107':str}).set_index('image_id').density107
    assert set(held.index)==set(split['eval'])
    cols = ['same_day','log_days','missing_day']+[c for v in prior.SETS['adapted'] for c in (v,v+'_margin')]
    parts = {k:np.arange(len(v)) for k,v in [('cal',cal),('eval',held)]}
    thresholds = {}
    for view in prior.VIEWS:
        train = split['fit'][META.orientation.loc[split['fit']].eq(view)]
        data = prior.feature_table(train,ids,matrices)
        y = META.identity.loc[train].to_numpy()
        a,b = np.triu_indices(len(y),1)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(data[cols],y[a]==y[b])
        for k,frame in [('cal',cal),('eval',held)]:
            i = np.flatnonzero(META.orientation.loc[frame.index].eq(view))
            sub = frame.index[i]
            pairs = prior.feature_table(sub,ids,matrices)
            tree = linkage(1-model.predict_proba(pairs[cols])[:,1],method='average')
            if k=='cal':
                thresholds[view] = prior.select(tree,META.identity.loc[sub].to_numpy())
            cluster = fcluster(tree,1-thresholds[view],criterion='distance')
            _,rep,labels = np.unique(cluster,return_index=True,return_inverse=True)
            parts[k][i] = i[rep[labels]]
    mode = None
    for k,base in [('cal',cal),('eval',held)]:
        initial = pd.factorize(base)[0]
        restored = prior.restore(base,parts[k])
        options = dict(parent=initial,**{m:prior.partition(initial,restored,m) for m in ('recluster','split','merge')})
        if k=='cal':
            mode = max(options,key=lambda m:adjusted_rand_score(META.identity.loc[base.index],options[m]))
        pd.DataFrame({'before':base,'adapted':options[mode]},index=base.index).to_csv(DEST/f'{fold}_{k}.csv')
    return dict(mode=mode,**thresholds)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    design,_ = designs()
    cal = calibration_data()
    rows,_,raw = prior.load()
    ids = rows.index
    matrices = dict(spots=raw[-2],fraction=raw[-1])
    with np.load(prior.BODY/'vectors.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for name in prior.IMAGE:
            x = data[name][loc]
            matrices[name] = x@x.T
    result = {}
    with np.load(DEST/'adapted.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for fold,split in design.items():
            x = data[fold][loc]
            matrices['adapted'] = x@x.T
            result[fold] = make(fold,split,cal[fold],ids,matrices)
            print(fold,result[fold],flush=True)
    (DEST/'partition_rules.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
