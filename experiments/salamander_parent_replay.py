"""Measure the fixed same-view models against the fully reconstructed parent."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_same_partition as prior
from experiments.graphs import META
from experiments.salamander_full_parent import DEST, disagreements


def same_view_predictions(index,fit,ids,matrices,rules):
    parts = {method:np.arange(len(index)) for method in prior.SETS}
    for view in prior.VIEWS:
        train = fit[META.orientation.loc[fit].eq(view)]
        identities = META.identity.loc[train].to_numpy()
        a,b = np.triu_indices(len(train),1)
        labelled = prior.feature_table(train,ids,matrices)
        i = np.flatnonzero(META.orientation.loc[index].eq(view))
        features = prior.feature_table(index[i],ids,matrices)
        for method, kept in prior.SETS.items():
            cols = ['same_day','log_days','missing_day']+[c for v in kept for c in (v,v+'_margin')]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.3,max_iter=500))
            model.fit(labelled[cols],identities[a]==identities[b])
            score = model.predict_proba(features[cols])[:,1]
            tree = linkage(1-score,method='average')
            groups = fcluster(tree,1-rules[method][view],criterion='distance')
            _,rep,labels = np.unique(groups,return_index=True,return_inverse=True)
            parts[method][i] = i[rep[labels]]
    return parts


def evaluate(old, parts, mode):
    codes = pd.factorize(old)[0]
    return codes if mode=='parent' else prior.partition(codes,prior.restore(old,parts),mode)


def main():
    rows,_,raw = prior.load()
    ids = rows.index
    matrices = dict(spots=raw[-2],fraction=raw[-1])
    with np.load(prior.BODY/'vectors.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for name in prior.IMAGE:
            x = data[name][loc]
            matrices[name] = x@x.T
    rules = json.loads((prior.DEST/'rules.json').read_text())
    scores, checks = [], []
    with np.load(prior.DEST/'adapted.npz') as bank:
        loc = pd.Index(bank['ids']).get_indexer(ids)
        assert loc.min()>=0
        for fold, design in prior.splits().items():
            role = {'new0':'new1','new1':'new0','original':'holdout'}[fold]
            old = prior.label_sets(fold)
            saved = pd.read_csv(prior.DEST/f'{fold}_eval_predictions.csv').set_index('image_id').loc[old.index]
            x = bank[fold][loc]
            matrices['adapted'] = x@x.T
            parts = same_view_predictions(old.index,design['fit'],ids,matrices,rules[fold])
            full = pd.read_csv(DEST/f'{role}_stages.csv',dtype={'density107':str}).set_index('image_id').density107.loc[old.index]
            result = full.to_frame('baseline')
            for name, local in parts.items():
                mode = rules[fold][name]['mode']
                gap = disagreements(evaluate(old,local,mode),saved[name])
                checks.append(dict(fold=fold,role=role,method=name,different=gap))
                assert not gap, checks[-1]
                pred = pd.Series(evaluate(full,local,mode),index=full.index)
                result[name] = pred
                for population, index in [('all',full.index),('outside_gallery',full.index[~META.known_in_gallery.loc[full.index]])]:
                    truth = META.identity.loc[index]
                    stats = prior.audit(full.loc[index].to_numpy(),pred.loc[index].to_numpy(),truth.to_numpy())
                    base = adjusted_rand_score(truth,full.loc[index])
                    scores.append(dict(fold=fold,role=role,population=population,method=name,mode=mode,photos=len(index),
                                       base_ari=base,delta=stats['ari']-base,**stats))
            result.to_csv(DEST/f'{role}_same_view.csv')
    pd.DataFrame(checks).to_csv(DEST/'adapter_controls.csv',index=False)
    pd.DataFrame(scores).to_csv(DEST/'adapter_evaluation.csv',index=False)


if __name__ == '__main__':
    main()
