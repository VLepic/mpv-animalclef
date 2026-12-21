"""Cross-fit the small dorsal pattern parent and test reference-based splits on new panels."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import pattern_clusters as pattern
from experiments import salamander_density_repeats as repeated
from experiments import salamander_expanded_density as original
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_gallery_panels import density

DEST = OUT/'109_salamander_density_transfer'
COLUMNS = ['miew','frozen','lora','elastic','rigid','density','contrast']


def choose(rows):
    train = rows[rows.split.eq('train')]
    ids = np.asarray(train.identity.unique(),dtype=str)
    for seed in range(10900,11900):
        rng = np.random.default_rng(seed)
        left,right = np.array_split(rng.permutation(ids),2)
        sides = [train[train.identity.isin(c)] for c in (left,right)]
        if all(s.orientation.eq('top').sum()>=391 and s.orientation.ne('top').sum()>=298 for s in sides):
            break
    else:
        raise ValueError('No feasible panel in the range of seeds')
    cases = {}
    for number,s in enumerate(sides):
        dorsal = s.orientation.eq('top')
        chosen = np.r_[rng.choice(s.index[dorsal],391,replace=False),rng.choice(s.index[~dorsal],298,replace=False)]
        cases[f'new{number}'] = pd.Index(np.sort(chosen),name='image_id')
    a,b = cases.values()
    assert set(train.identity.loc[a]).isdisjoint(train.identity.loc[b])
    pd.concat([train.loc[v,['identity','orientation','known_in_gallery']].assign(panel=k,seed=seed)
               for k,v in cases.items()]).to_csv(DEST/'panels.csv')
    return cases


def dorsal_features():
    with np.load(pattern.DEST/'ribbons.npz') as data:
        all_ids = pd.Index(data['image_id'],name='image_id')
        take = META.orientation.loc[all_ids].eq('top').to_numpy()
        assert data['valid'][take].all()
        ids = all_ids[take]
        raw = data['patterns'][take]
    means = raw.mean(axis=(1,2))
    dev = raw.std(axis=(1,2))
    ribbon = np.ascontiguousarray((raw-means[:,None,None])/np.maximum(.08,dev[:,None,None]))
    features = {}
    for path,fields in [(OUT/'62_reference_gallery/salamander/miew.npz',{'vectors':'miew'}),
                        (OUT/'60_species_lora/salamander/vectors.npz',{'frozen':'frozen','adapted':'lora'})]:
        with np.load(path) as data:
            pos = pd.Index(data['image_id']).get_indexer(ids)
            assert pos.min()>=0
            for src,dst in fields.items():
                vectors = normalize(data[src][pos])
                features[dst] = vectors@vectors.T
    features['density'] = -np.abs(means[:,None]-means)
    features['contrast'] = -np.abs(dev[:,None]-dev)
    a,b = np.triu_indices(len(ids),1)
    both = pattern.ribbon_similarity(ribbon,a,b)
    for k,name in enumerate(('elastic','rigid')):
        matrix = np.zeros((len(ids),len(ids)),np.float32)
        matrix[a,b] = matrix[b,a] = both[:,k]
        features[name] = matrix
    return ids,features


def pairs(keys,ids,features):
    v = ids.intersection(keys)
    pos = ids.get_indexer(v)
    a,b = np.triu_indices(len(v),1)
    frame = pd.DataFrame({name:features[name][pos[a],pos[b]] for name in COLUMNS})
    truth = META.identity.loc[v]
    assert truth.notna().all()
    frame['same'] = truth.to_numpy()[a]==truth.to_numpy()[b]
    return frame


def verifier(fit,cal,ids,features):
    assert set(META.identity.loc[fit]).isdisjoint(META.identity.loc[cal])
    f,c = pairs(fit,ids,features),pairs(cal,ids,features)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.5,max_iter=500))
    model.fit(f[COLUMNS],f.same)
    score = model.predict_proba(c[COLUMNS])[:,1]
    return model, float(np.quantile(score[c.same],.05))


def pattern_parent(before,ids,features,model,threshold):
    pred = before.copy()
    for name,members in before.groupby(before).groups.items():
        if not 2<=len(members)<=4 or not META.orientation.loc[members].eq('top').all():
            continue
        pos = ids.get_indexer(members)
        a,b = np.triu_indices(len(pos),1)
        frame = pd.DataFrame({k:features[k][pos[a],pos[b]] for k in COLUMNS})
        tree = linkage(1-model.predict_proba(frame)[:,1],method='average')
        cluster = fcluster(tree,1-threshold,criterion='distance')
        repeated.assign(pred,members,name,cluster,'kresba109')
    return pred


def pattern_checks(ids,features):
    src = pd.read_csv(OUT.parent/'experiments/salamander_unordered/split.csv')
    model,floor = verifier(src[src.role.eq('fit')].image_id,src[src.role.eq('cal')].image_id,ids,features)
    checks=[]
    for role in ('eval','test'):
        f = pd.read_csv(pattern.DEST/f'{role}_selected.csv',dtype=str).set_index('image_id')
        f.index = f.index.astype(int)
        pred = pattern_parent(f.before,ids,features,model,floor)
        error = int(np.sum(repeated.together(pred)!=repeated.together(f.after))//2)
        assert error==0,(role,error)
        checks.append(dict(role=role,images=len(pred),different_pairs=error,floor=floor))
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)


def enlarged(role,query,rows,models,evidence,cal,work):
    path = DEST/f'{role}_densities.csv'
    if path.exists():
        frame = pd.read_csv(path,dtype=str).set_index('image_id')
        frame.index = frame.index.astype(int)
        assert frame.index.equals(query)
        return frame
    train = rows[rows.split.eq('train')]
    extras = train[~train.identity.isin(rows.identity.loc[query])]
    splits_by_name = {'before':pd.Index([],dtype=int),'all':extras.index}
    for seed in repeated.SEEDS:
        draws = original.distractors(extras,seed)
        for side in repeated.SIDES:
            splits_by_name[f'{seed}_{side}'] = draws[side]
    groups = pd.DataFrame(index=query)
    photos=[]
    for label,extras in splits_by_name.items():
        keys = query.union(extras).sort_values()
        assert not len(query.intersection(extras))
        groups[label] = density('subset',keys,rows,models,evidence,cal,work).loc[query]
        photos.extend(dict(enlargement=label,image_id=i) for i in extras)
    pd.DataFrame(photos).to_csv(DEST/f'{role}_references.csv.gz',index=False)
    groups.to_csv(path)
    return groups


def repair(frame,parent,rows,spots):
    pred = {label:parent.copy() for label in ('small','medium','both')}
    inventory = []
    for name,members in repeated.eligible_groups(pd.DataFrame({'before':parent,'density':frame.before}),2,12):
        small = len(members)<=4
        pos = rows.index.get_indexer(members)
        assert pos.min()>=0
        keep = spots[np.ix_(pos,pos)] >= (12 if small else 24)
        for col in frame.columns.drop('before'):
            keep |= repeated.together(frame.loc[members,col])
        parts = repeated.components(keep)
        a,b = np.triu_indices(len(members),1)
        truth = rows.identity.loc[members].to_numpy(dtype=str)
        errors = truth[a]!=truth[b]
        cut = parts[a]!=parts[b]
        inventory.append(dict(group=name,method='small' if small else 'medium',images=len(members),
                              identities=len(set(truth)),wrong_before=int(errors.sum()),
                              removed=int(cut.sum()),wrong_removed=int((errors & cut).sum())))
        for method in ('small' if small else 'medium','both'):
            repeated.assign(pred[method],members,name,parts,'rozpad109')
    return pred,inventory


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows,spots,_ = load()
    cases = choose(rows)
    ids,features = dorsal_features()
    pattern_checks(ids,features)
    ordered = META[META.dataset.eq(SALAMANDER)].sort_index()
    models,evidence = original.bank(ordered)
    _,_,views = splits()
    gallery = views[SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    metrics,edits,dev,groups = [],[],[],[]
    with TemporaryDirectory() as work:
        for i,(role,query) in enumerate(cases.items()):
            opposite = cases[f'new{1-i}']
            names = np.asarray(rows.identity.loc[opposite].unique(),dtype=str)
            choice = np.random.default_rng(10921+i).permutation(names)
            fit_ids,cal_ids = np.array_split(choice,2)
            fit = opposite[rows.identity.loc[opposite].isin(fit_ids)]
            calibration = opposite[rows.identity.loc[opposite].isin(cal_ids)]
            assert set(rows.identity.loc[query]).isdisjoint(np.r_[fit_ids,cal_ids])
            model,floor = verifier(fit,calibration,ids,features)
            dev.extend(dict(role=role,stage=stage,image_id=image_id,floor=floor) for stage,keys in [('fit',fit),('cal',calibration)] for image_id in keys)
            frame = enlarged(role,query,ordered,models,evidence,cal,Path(work))
            corrected = pattern_parent(frame.before,ids,features,model,floor)
            out = {}
            for name,parent in [('density',frame.before),('pattern',corrected)]:
                pred,inventory = repair(frame,parent,rows,spots)
                groups.extend(dict(role=role,parent=name,**g) for g in inventory)
                out[name] = parent
                for method,group in pred.items():
                    out[f'{name}_{method}'] = group
                    edits.append(original.removed_pairs(role,parent,group,rows).assign(parent=name,method=method))
                    metrics.extend(dict(parent=name,method=method,**stats) for stats in repeated.measure(role,parent,group))
                metrics.extend(dict(parent=name,method='increment',**stats) for stats in repeated.measure(role,pred['medium'],pred['both']))
            pd.DataFrame(out).to_csv(DEST/f'{role}_predictions.csv')
            print(role,len(query),'done',flush=True)
        atomic_npz(evidence.path,counts=evidence.cache)
    scores = pd.DataFrame(metrics)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(edits,ignore_index=True).to_csv(DEST/'removed_pairs.csv',index=False)
    pd.DataFrame(dev).to_csv(DEST/'pattern_fit.csv.gz',index=False)
    pd.DataFrame(groups).to_csv(DEST/'groups.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
