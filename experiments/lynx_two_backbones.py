"""Measure complementary evidence from two species-adapted backbones for lynx clustering."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lynx_masked_partition as original
from experiments.graphs import META,OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT/'154_lynx_two_backbones'
SPATIAL = OUT/'134_lynx_spatial_lora'
TRANSFER = OUT/'136_lynx_population_transfer'
METHODS = ('control_regions','spatial_global','spatial_regions')


def paths():
    cases = original.parents()|original.panels()
    for panel in ('balanced','full_capped'):
        cases[panel] = pd.read_csv(TRANSFER/f'{panel}_predictions.csv',dtype={'before':str}).set_index('image_id').before
    return cases


def cosine(v):
    x = v.astype(np.float32)
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    return (x/np.maximum(norm,1e-8))@(x/np.maximum(norm,1e-8)).T


def mega(frame, data):
    pos = data['index'].get_indexer(frame.index)
    assert pos.min()>=0
    a,b = np.triu_indices(len(frame),1)
    pairs = pd.DataFrame(index=pd.RangeIndex(len(a)))
    mass = data['mass'][pos]
    body = mass.sum(axis=1)>0
    for name in ('full','body'):
        sim = cosine(data[name][pos])
        np.fill_diagonal(sim,-np.inf)
        if name=='body':
            sim[:,~body] = -np.inf
        kth = np.partition(sim,-5,axis=1)[:,-5]
        pairs['mega_'+name] = sim[a,b]
        pairs['mega_'+name+'_margin'] = sim[a,b]-np.maximum(kth[a],kth[b])
    sufficient = np.minimum(mass[a],mass[b]).astype('f')
    sufficient[sufficient<2] = 0
    side = META.orientation.loc[frame.index].fillna('').to_numpy()
    valid = (side[a]==side[b]) & np.isin(side[a],['left','right']) & ((sufficient>0).sum(axis=1)>=3)
    weights = sufficient[valid]/sufficient[valid].sum(axis=1,keepdims=True)
    pairs['mega_regions_available'] = valid
    aa,bb = a[valid],b[valid]
    for key in ('region','residual'):
        values = np.column_stack([cosine(data[key][pos,i])[aa,bb] for i in range(6)])
        pairs['mega_'+key] = 0.
        pairs.loc[valid,'mega_'+key] = (values*weights).sum(axis=1)
        if key=='residual':
            pairs['mega_second_residual'] = 0.
            pairs.loc[valid,'mega_second_residual'] = np.sort(np.where(weights>0,values,-2),axis=1)[:,-2]
    return pairs,body[a]&body[b]


def fit_model(frame,target,mask,cols):
    return make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(frame.loc[mask,cols],target[mask])


def main():
    cases = paths()
    trained = set(META.identity.loc[cases['train'].index])
    cal = set(META.identity.loc[cases['cal'].index])
    assert trained.isdisjoint(cal)
    for folder in (original.DEST,SPATIAL):
        photos = pd.read_csv(folder/'training_photos.csv')
        assert set(photos.identity)<=trained
    with np.load(original.DEST/'vectors.npz') as data:
        body = dict(data)
    ids = pd.Index(body.pop('ids'))
    banks = {}
    for kind in ('control','spatial'):
        with np.load(SPATIAL/f'{kind}.npz') as data:
            banks[kind] = dict(data)
        banks[kind]['index'] = pd.Index(banks[kind].pop('ids'))
    basis = joblib.load(original.DEST/'pair_models.joblib')
    models,rules = {},{}
    checks,scores,grid,drop = [],[],[],[]
    for role,base in cases.items():
        labels = META.identity.loc[base.index]
        y = labels.to_numpy() if role!='test' else None
        if role not in ('cal','train','test'):
            assert (trained|cal).isdisjoint(set(y))
        prior,good = original.make_pairs(base,ids,body)
        backup = basis['whole'].predict_proba(prior[original.columns('whole')])[:,1]
        scores135 = backup.copy()
        scores135[good] = basis['adapted'].predict_proba(prior.loc[good,original.columns('adapted')])[:,1]
        base_code = pd.factorize(base)[0]
        if role!='train':
            old_tree = linkage(1-scores135,method='average')
            reproduced = fcluster(old_tree,.7,criterion='distance')
            refdir = TRANSFER if role in ('balanced','full_capped') else original.DEST
            old = pd.read_csv(refdir/f'{role}_predictions.csv').set_index('image_id').adapted.loc[base.index]
            difference = disagreements(reproduced,old)
            checks.append(dict(panel=role,images=len(base),different=difference))
            assert difference==0,checks[-1]
        out = base.to_frame('before')
        if role!='train':
            out['parent135'] = old
        for kind,b in banks.items():
            features,ok = mega(base,b)
            mask = good&ok
            stack = pd.concat([prior,features],axis=1)
            for name in [m for m in METHODS if m.startswith(kind+'_')]:
                cols = original.columns('adapted')+[c for c in features if (name.endswith('_regions') or c.startswith(('mega_full','mega_body')))]
                if role=='train':
                    a,bb = np.triu_indices(len(base),1)
                    models[name] = fit_model(stack,y[a]==y[bb],mask,cols)
                    continue
                probability = scores135.copy()
                probability[mask] = models[name].predict_proba(stack.loc[mask,cols])[:,1]
                tree = linkage(1-probability,method='average')
                if role=='cal':
                    choice,table = original.choose(tree,base_code,y,name)
                    grid.extend(table)
                    rules[name] = {k:choice[k] for k in ('cut','mode')}
                rule = rules[name]
                if rule['mode']=='parent':
                    pred = base_code
                else:
                    parts = fcluster(tree,1-rule['cut'],criterion='distance')
                    pred = original.partition(base_code,parts,rule['mode'])
                result = audit(old.to_numpy(),pred,y)
                if y is not None:
                    result.update(delta=result['ari']-adjusted_rand_score(y,old),initial_ari=adjusted_rand_score(y,base))
                    if name=='spatial_regions' and role not in ('train','cal'):
                        for who in np.unique(y):
                            take = y!=who
                            if take.sum()>1:
                                change = adjusted_rand_score(y[take],pred[take])-adjusted_rand_score(y[take],old.to_numpy()[take])
                                drop.append(dict(panel=role,omitted=who,delta=change))
                scores.append(dict(panel=role,method=name,**rule,**result))
                out[name] = pred
        if role!='train':
            out.to_csv(DEST/f'{role}_predictions.csv')
        print(role,len(base),flush=True)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    pd.DataFrame(grid).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(drop).to_csv(DEST/'leave_one_out.csv',index=False)
    data = pd.DataFrame(scores)
    data.to_csv(DEST/'evaluation.csv',index=False)
    joblib.dump(models,DEST/'pair_models.joblib')
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    d = data[data.method.eq('spatial_regions')].set_index('panel').delta
    ok = d.loc[['mixed','full_capped','unseen']].gt(0).all() and d.loc[['panel_a','panel_b']].mean()>0
    (DEST/'decision.json').write_text(json.dumps(dict(main_pass=bool(ok)),indent=2)+'\n')
    print(d.to_string(),flush=True)


if __name__=='__main__':
    main()
