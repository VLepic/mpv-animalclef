"""Restrict a within-view salamander cut to agreement and weak geometric support."""
import json
from itertools import product

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments.salamander_boundary.run import visual_features
from experiments import salamander_parent_verifier as registration
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_full_parent import DEST as FULL
from experiments.salamander_same_partition import DEST as MODELS

DEST = OUT/'143_salamander_agreed_splits'
OPTIONS = list(product((2,4,8,12,24),(.15,.30,.50,2.0)))


def parts():
    cases = {}
    for fold,held in [('new0','new1'),('new1','new0'),('original','holdout')]:
        for label in ('cal','eval','test'):
            file = (FULL/f'{held}_same_view.csv' if label=='eval' else MODELS/f'{fold}_{label}_predictions.csv')
            frame = pd.read_csv(file).set_index('image_id').rename(columns={'baseline':'before'})
            cases[fold,label] = frame
    return cases


def candidates(frame):
    view = META.orientation.loc[frame.index]
    for _, ids in frame.groupby('before').groups.items():
        if 2 <= len(ids) <= 12 and view.loc[ids].nunique()==1 and view.loc[ids[0]] in ('top','right'):
            yield ids


def measured_groups(cases):
    originals, counts, _ = load()
    rows, sim = registration.inputs()
    mapping = pd.Series(np.arange(len(rows)),index=rows.image_id)
    required = set()
    for frame in cases.values():
        for ids in candidates(frame):
            a,b = np.triu_indices(len(ids),1)
            i,j = mapping.loc[ids].to_numpy()[a],mapping.loc[ids].to_numpy()[b]
            required.update(zip(np.minimum(i,j),np.maximum(i,j)))
    existing = pd.read_csv(FULL/'registration.csv').set_index(['i','j'])
    missing = required-set(existing.index)
    extra = visual_features(rows,sim,missing,DEST/'extra_pairs.csv') if missing else existing.iloc[0:0]
    features = pd.concat([existing,extra.loc[sorted(missing)]]).sort_index()
    output = {}
    for key, frame in cases.items():
        groups = []
        for ids in candidates(frame):
            a,b = np.triu_indices(len(ids),1)
            i,j = mapping.loc[ids].to_numpy()[a],mapping.loc[ids].to_numpy()[b]
            e = features.loc[list(zip(np.minimum(i,j),np.maximum(i,j)))]
            dice = np.where(e.registered.eq(1),e.dice,-1.)
            positions = originals.index.get_indexer(ids)
            assert np.min(positions)>=0
            d = counts[positions[a],positions[b]]
            votes = {}
            for name in ('adapted','combined','spots'):
                assign = frame.loc[ids,name].to_numpy()
                votes[name] = assign[a]==assign[b]
            groups.append((ids,a,b,d,dice,{'adapted':votes['adapted'],'agreement':np.logical_or.reduce(list(votes.values()))}))
        output[key] = groups
    return output


def predict(frame,groups,method,setting):
    before = frame.before.astype(str)
    prediction = before.copy()
    changes = []
    if setting is None:
        return prediction,changes
    spot, registration_cut = setting
    for ids,a,b,d,dice,votes in groups:
        keep = votes[method] | (d>=spot) | (dice>=registration_cut)
        if keep.all():
            continue
        graph = np.eye(len(ids),dtype=bool)
        graph[a[keep],b[keep]] = True
        n,labels = connected_components(graph,directed=False)
        if n>1:
            prediction.loc[ids] = [f'{before.at[ids[0]]}_cut143_{c}' for c in labels]
            cut = labels[a]!=labels[b]
            changes.extend((int(min(i,j)),int(max(i,j)),len(ids),int(cut.sum())) for i,j in zip(ids[a[cut]],ids[b[cut]]))
    return prediction,changes


def metrics(frame,pred,edits,role):
    out = dict(groups_changed=frame.before.groupby(frame.before).apply(lambda c:pred.loc[c.index].nunique()>1).sum(),
               removed=len(edits))
    if role!='test':
        right = sum(META.identity.at[a]!=META.identity.at[b] for a,b,_,_ in edits)
        out.update(correct=right,precision=right/len(edits) if edits else None)
        for field, ix in [('delta',frame.index),('outside_delta',frame.index[~META.known_in_gallery.loc[frame.index]])]:
            y = META.identity.loc[ix]
            out[field] = adjusted_rand_score(y,pred.loc[ix])-adjusted_rand_score(y,frame.before.loc[ix])
    return out


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    frames = parts()
    groups = measured_groups(frames)
    cal, scores, records = [], [], []
    for fold in ('new0','new1','original'):
        key = fold,'cal'
        for method in ('agreement','adapted'):
            frame = frames[key]
            rows = []
            for n,dice in OPTIONS:
                pred,edges = predict(frame,groups[key],method,(n,dice))
                stats = metrics(frame,pred,edges,'cal')
                rows.append(dict(fold=fold,method=method,points=n,dice=dice,**stats))
            cal.extend(rows)
            valid = [r for r in rows if r['groups_changed']>=3 and r['precision']>=.95 and r['delta']>0]
            best = max(valid,key=lambda r:(r['correct'],-r['points'],-r['dice'])) if valid else {}
            setting = (best['points'],best['dice']) if best else None
            for role in ('cal','eval','test'):
                key = fold,role
                frame = frames[key]
                pred,edges = predict(frame,groups[key],method,setting)
                stats = metrics(frame,pred,edges,role)
                scores.append(dict(fold=fold,role=role,method=method,points=best.get('points'),dice=best.get('dice'),**stats))
                records.extend(dict(fold=fold,role=role,method=method,a=a,b=b,group_size=size,removed_from_group=count)
                               for a,b,size,count in edges)
            key = fold,'cal'
    grid = pd.DataFrame(cal)
    grid.to_csv(DEST/'calibration.csv',index=False)
    score = pd.DataFrame(scores)
    score.to_csv(DEST/'evaluation.csv',index=False)
    edges = pd.DataFrame(records,columns=['fold','role','method','a','b','group_size','removed_from_group'])
    edges.to_csv(DEST/'removed_pairs.csv',index=False)
    trial = score[score.method.eq('agreement') & score.role.eq('eval')]
    edited = edges[edges.method.eq('agreement') & edges.role.eq('test')]
    unanimous = edited.groupby(['a','b']).fold.nunique().eq(3)
    eligible = (trial.delta.gt(0)&trial.precision.ge(.95)&trial.outside_delta.ge(0)).all()
    decision = dict(all_panels_pass=bool(eligible),shared_competition_pairs=int(unanimous.sum()),
                    meets_validation_and_has_test_changes=bool(eligible and unanimous.any()))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(score.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
