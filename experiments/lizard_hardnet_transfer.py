"""Replay the three fitted patch models on the independent natural and mixed panels of 176."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lizard_registered_hardnet_eval as study
from experiments.lizard_belly_eval import options
from experiments.lizard_recapture_evaluate import measure
from experiments.lizard_registered_hardnet import DEST

FRESH = study.OUT/'176_lizard_unused_recaptures'


def usable(role):
    frame=pd.read_csv(DEST/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
    return frame[frame.usable_patches & frame.usable_texture].reset_index(drop=True)


def apply(role, base, models, thresholds):
    d=usable(role)
    outcome=base.to_frame('before')
    for method,feat in study.features(d).items():
        score=models[method].predict_proba(feat)[:,1]
        opts=options(d[['a','b']].assign(score=score),base,None)
        cuts=thresholds[method]
        selected=opts[opts.score.ge(cuts)] if cuts is not None else opts.iloc[:0]
        outcome[method]=base.replace(dict(zip(selected.two,selected.one,strict=True)))
    return outcome


def run(role):
    fit=study.labels('fit')
    frame=usable('fit')
    y=fit.identity.loc[frame.a].to_numpy()==fit.identity.loc[frame.b].to_numpy()
    models={name:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x,y)
            for name,x in study.features(frame).items()}
    thresholds=json.loads((DEST/'rules.json').read_text())
    for name in ('cal',*study.HELD,'test'):
        replay=apply(name,study.labels(name).hsu,models,thresholds)
        recorded=pd.read_csv(DEST/f'{name}_predictions.csv',dtype={'image_id':str}).set_index('image_id')
        assert np.array_equal(replay.astype(str).to_numpy(),recorded.loc[replay.index].astype(str).to_numpy())
    inventory=pd.read_csv(FRESH/'photos.csv',dtype={'image_id':str})
    core_ids=inventory.loc[inventory.role.eq('texas176') & inventory.identity.notna(),'image_id']
    rows=inventory[inventory.role.eq(role)].set_index('image_id')
    base=pd.read_csv(FRESH/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').before
    assert set(base.index)==set(rows.index)
    pred=apply(role,base,models,thresholds)
    pred.to_csv(DEST/f'{role}_predictions.csv')
    truth=rows.identity.loc[base.index]
    known=truth.notna().to_numpy()
    core=base.index.isin(core_ids)
    assert core.sum()==142 and known[core].all()
    i,j=np.triu_indices(len(base),1)
    results, links=[],[]
    for name in study.METHODS:
        labels=pred[name]
        diff=(base.to_numpy()[i]!=base.to_numpy()[j]) & (labels.to_numpy()[i]==labels.to_numpy()[j])
        for cohort,mask in [('labelled',known),('shared142',core)]:
            ix=np.column_stack(np.triu_indices(mask.sum(),1))
            report=measure(base.to_numpy()[mask],labels.to_numpy()[mask],ix,truth.to_numpy()[mask])
            results.append(dict(role=role,cohort=cohort,method=name,photos=len(base),known=mask.sum(),total_added=int(diff.sum()),
                       cross_species=int((diff & (known[i]!=known[j])).sum()),both_unknown=int((diff & ~known[i] & ~known[j]).sum()),**report))
        for a,b in zip(i[diff],j[diff],strict=True):
            tag='known' if known[a] and known[b] else 'cross_species' if known[a] or known[b] else 'unlabelled'
            correct=bool(truth.iloc[a]==truth.iloc[b]) if tag=='known' else False if tag=='cross_species' else None
            links.append(dict(method=name,a=base.index[a],b=base.index[b],kind=tag,correct=correct))
    pd.DataFrame(links).to_csv(DEST/f'{role}_added_pairs.csv',index=False)
    report=pd.DataFrame(results)
    report.to_csv(DEST/f'{role}_transfer.csv',index=False)
    print(report[['role','method','total_added','added','good','cross_species','both_unknown','delta']].to_string(index=False),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('role',choices=['natural176','texas176'])
    run(args.parse_args().role)
