"""Choose independent replacements of salamander clusters using calibrated pair evidence."""
from hashlib import sha256
import json

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.salamander_boundary.run import visual_features
from experiments import salamander_parent_verifier as registration
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_agreed_splits import FULL, MODELS, parts

DEST = OUT/'144_salamander_component_selection'
PAIR_COST = .31
CUTS = (0.,.05,.10,.20)
FEATURES = ['added','spots','adapted','global_score','registered','dice','iou','sift','same_day','top']


def changed(frame):
    n = len(frame)
    a,b = np.triu_indices(n,1)
    original, adapted = [frame[col].to_numpy() for col in ('before','adapted')]
    old, new = original[a]==original[b], adapted[a]==adapted[b]
    graph = np.eye(n,dtype=bool)
    graph[a[old|new],b[old|new]] = True
    _, groups = connected_components(graph,directed=False)
    delta = old!=new
    ids = frame.index.to_numpy()
    view = META.orientation.loc[ids].to_numpy()
    diff = pd.DataFrame(dict(a=ids[a[delta]],b=ids[b[delta]],component=groups[a[delta]],
                             added=new[delta],same_view=(view[a[delta]]==view[b[delta]])&np.isin(view[a[delta]],['top','right'])))
    diff['allowed'] = diff.groupby('component').same_view.transform('all')
    diff['changes'] = diff.groupby('component').a.transform('size')
    members = {c:ids[groups==c] for c in diff.component.unique()}
    return diff, members


def extract(frames, embeddings_path=MODELS/'adapted.npz', destination=DEST, additional_cache=(), labelled_roles=None):
    rows, counts, _ = load()
    image_rows, sim = registration.inputs()
    order = pd.Series(np.arange(len(image_rows)),index=image_rows.image_id)
    all_pairs, components, needed = {},{},set()
    for key, frame in frames.items():
        edges, components[key] = changed(frame)
        i,j = order.loc[edges.a].to_numpy(),order.loc[edges.b].to_numpy()
        edges['i'],edges['j'] = np.minimum(i,j),np.maximum(i,j)
        needed.update(zip(edges.i,edges.j))
        all_pairs[key] = edges
    prev = [FULL/'registration.csv',OUT/'143_salamander_agreed_splits/extra_pairs.csv',*additional_cache]
    cached = pd.concat([pd.read_csv(p) for p in prev]).drop_duplicates(['i','j']).set_index(['i','j'])
    missing = needed-set(cached.index)
    extra = visual_features(image_rows,sim,missing,destination/'registration.csv') if missing else cached.iloc[:0]
    cache = pd.concat([cached,extra.loc[sorted(missing)]]).sort_index()
    with np.load(embeddings_path) as data:
        lookup = pd.Index(data['ids'])
        for (fold,role),e in all_pairs.items():
            reg = cache.loc[list(zip(e.i,e.j))]
            for col in ('global_score','registered','dice','iou','sift'):
                e[col] = reg[col].to_numpy()
            ma,mb = rows.index.get_indexer(e.a),rows.index.get_indexer(e.b)
            ia,ib = lookup.get_indexer(e.a),lookup.get_indexer(e.b)
            assert all((pos>=0).all() for pos in (ma,mb,ia,ib))
            e['spots'] = np.log1p(counts[ma,mb].astype(float))
            x = data[fold]
            e['adapted'] = np.einsum('ij,ij->i',x[ia],x[ib])
            dates = META.date
            e['same_day'] = dates.loc[e.a].notna().to_numpy() & (dates.loc[e.a].to_numpy()==dates.loc[e.b].to_numpy())
            e['top'] = META.orientation.loc[e.a].eq('top').to_numpy()
            if (role!='test' if labelled_roles is None else role in labelled_roles):
                e['truth'] = META.identity.loc[e.a].to_numpy()==META.identity.loc[e.b].to_numpy()
            e['sign'] = np.where(e.added,1,-1)
    return all_pairs,components


def estimate(train, target, features):
    cols = FEATURES if features=='visual' else ['added']
    assert train.truth.nunique()==2
    reg = make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500)).fit(train[cols],train.truth)
    return reg.predict_proba(target[cols])[:,1]


def score_pairs(train,target,features):
    out = target[['component','changes','allowed','sign']].copy()
    out['value'] = out.sign*(estimate(train,target,features)-PAIR_COST)
    out['usable'] = out.allowed & out.changes.le(train.changes.max())
    if 'truth' in target:
        out['observed'] = out.sign*(target.truth.astype(float)-PAIR_COST)
    return out


def accepted(scored, cut):
    if cut is None:
        return set()
    value = scored[scored.usable].groupby('component').value.mean()
    return set(value[value>cut].index)


def calibrate(cal,features):
    allowed = cal[cal.allowed]
    blocks = GroupKFold(n_splits=4,shuffle=True,random_state=144)
    checks = []
    for group,(train,val) in enumerate(blocks.split(allowed,groups=allowed.component)):
        out = score_pairs(allowed.iloc[train],allowed.iloc[val],features)
        for cut in CUTS:
            take = accepted(out,cut)
            selected = out[out.component.isin(take)]
            checks.append(dict(block=group,cut=cut,components=len(take),
                               pairs=len(selected),real_gain=float(selected.observed.sum())))
    table = pd.DataFrame(checks)
    valid = []
    for floor, g in table.groupby('cut'):
        if (g.real_gain>0).sum()>=3 and (g.real_gain>=0).all():
            valid.append((g.real_gain.sum(),floor))
    return max(valid)[1] if valid else None, table


def apply(frame, members, take):
    pred = frame.before.astype(str).map(lambda value:'old_'+value)
    for c in take:
        idx = members[c]
        pred.loc[idx] = 'new_'+str(c)+'_'+frame.adapted.loc[idx].astype(str)
    return pred


def stats(frame, pred, index, labelled):
    y = META.identity.loc[index].to_numpy() if labelled else None
    old,new = frame.before.loc[index].to_numpy(),pred.loc[index].to_numpy()
    out = audit(old,new,y)
    if labelled:
        out.update(delta=out['ari']-adjusted_rand_score(y,old))
    return out


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    frames = parts()
    all_pairs, members = extract(frames)
    cal_log, overall, detail, selected, signature = [],[],[],{},{}
    for fold in ('new0','new1','original'):
        cal = all_pairs[fold,'cal']
        for variant in ('direction','visual'):
            cut, check = calibrate(cal,variant)
            cal_log.append(check.assign(fold=fold,variant=variant))
            for role in ('eval','test'):
                key = fold,role
                e = all_pairs[key]
                frame = frames[key]
                sc = score_pairs(cal[cal.allowed],e,variant)
                take = accepted(sc,cut)
                pred = apply(frame,members[key],take)
                selected[fold,role,variant] = pred
                counts = audit(frame.before.to_numpy(),pred.to_numpy(),None)
                assert counts['added']==int(e.loc[e.component.isin(take),'added'].sum())
                assert counts['added']+counts['removed']==int(e.component.isin(take).sum())
                if role=='test' and variant=='visual':
                    signature[fold] = {}
                for c,g in sc.groupby('component'):
                    line = dict(fold=fold,role=role,variant=variant,component=c,photos=len(members[key][c]),
                                changes=len(g),mean_value=g.value.mean(),supported=g.usable.all(),accepted=c in take)
                    if role!='test':
                        line['real_gain'] = g.observed.sum()
                    if role=='test' and variant=='visual' and c in take:
                        s = pred.loc[members[key][c]]
                        assignment = sorted(tuple(sorted(idx)) for idx in s.groupby(s).groups.values())
                        digest = sha256(repr(assignment).encode()).hexdigest()
                        signature[fold][digest] = members[key][c]
                        line['signature'] = digest
                    detail.append(line)
                scopes = {'all':frame.index}
                if role!='test':
                    scopes['outside_gallery'] = frame.index[~META.known_in_gallery.loc[frame.index]]
                for scope,index in scopes.items():
                    overall.append(dict(fold=fold,role=role,variant=variant,scope=scope,images=len(index),cut=cut,
                                        components=len(take),**stats(frame,pred,index,role!='test')))
    scores = pd.DataFrame(overall)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(cal_log,ignore_index=True).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(detail).to_csv(DEST/'components.csv.gz',index=False)
    common = set.intersection(*(set(d) for d in signature.values()))
    q = scores[scores.variant.eq('visual') & scores.role.eq('eval')]
    passed = q[q.scope.eq('all')].delta.gt(0).all() and q[q.scope.eq('outside_gallery')].delta.ge(0).all()
    base = frames['original','test'].before
    result = ('old_'+base.astype(str)).copy()
    for key in common:
        group = signature['original'][key]
        result.loc[group] = selected['original','test','visual'].loc[group]
    info = audit(base.to_numpy(),result.to_numpy(),None)
    result.to_frame('cluster').to_csv(DEST/'competition_consensus.csv')
    decision = dict(positive_transfer=bool(passed),confirmed_components=len(common),**info)
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(scores.to_string(index=False),decision,flush=True)


if __name__=='__main__':
    main()
