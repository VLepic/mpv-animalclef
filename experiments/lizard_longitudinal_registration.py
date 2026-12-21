"""Refit bidirectional lizard registrations after withholding full longitudinal strips."""
import hashlib
from itertools import combinations, product
import json

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_lizard_matching import OUTPUT
from experiments.graphs import OUT, ROOT
from experiments.lizard_alignment_features import registration
from experiments.lizard_dense_belly import PANELS, sources
from experiments.lizard_new_recaptures import DEST as FRESH, NEW
from experiments.lizard_recapture_evaluate import masks_for

DEST = OUT/'174_lizard_longitudinal_registration'
TEXTURE = OUT/'132_lizard_registered_belly_texture'
ROLES = ('cal','holdout',*NEW,'test')
MODELS = ('combined','rank_texture')


def layout(mask):
    y,x = np.where(mask)
    pixels = np.column_stack((x,y)).astype('f')
    center = pixels.mean(axis=0)
    _, basis = np.linalg.eigh(np.cov(pixels.T))
    axis = basis[:,1]
    projected = (pixels-center) @ basis
    lo,hi = np.quantile(projected[:,1], [.01,.99])
    cut = lo+(hi-lo)*np.array([1/3,2/3])
    targets = [np.zeros(2)]
    for dim in (0,1):
        for fraction in (.2,.8):
            pos = np.zeros(2)
            pos[dim] = np.quantile(projected[:,dim],fraction)
            targets.append(pos)
    anchors = pixels[cdist(targets,projected).argmin(axis=1)]
    return center, axis, cut, anchors


def strip(points, region):
    center, axis, cuts, _ = region
    return np.searchsorted(cuts,(points-center)@axis)


def apart(p,q,radius):
    accepted = []
    for i in range(len(p)):
        if not accepted or (np.linalg.norm(p[accepted]-p[i],axis=1).min()>=radius and
                            np.linalg.norm(q[accepted]-q[i],axis=1).min()>=radius):
            accepted.append(i)
    return len(accepted)


def project(x, matrix):
    return x @ matrix[:,:2].T + matrix[:,2]


def two_ways(p,q,region1,region2):
    f,u = registration(p,q)
    g,v = registration(q,p)
    if f is None or g is None or apart(p[u],q[u],10) < 4 or apart(p[v],q[v],10) < 4:
        return None
    def error(region,one,two):
        a = region[-1]
        return np.linalg.norm(project(project(a,one),two)-a,axis=1)
    cycle = max(np.quantile(error(region1,f,g),.9),np.quantile(error(region2,g,f),.9))
    return f,g,np.union1d(u,v),float(cycle)


def inspect(p,q,region1,region2):
    main = two_ways(p,q,region1,region2)
    detail = dict(points=len(p),fit=False,cycle_error=np.nan,cycle=False,left_strips=0,right_strips=0,passed=False)
    folds = []
    if main is None:
        return detail,folds
    detail.update(fit=True,cycle_error=main[-1],cycle=main[-1]<=5.)
    for side,allocation in [('left',strip(p,region1)),('right',strip(q,region2))]:
        for band in range(3):
            hold = allocation==band
            reduced = two_ways(p[~hold],q[~hold],region1,region2)
            row = dict(side=side,band=band,held=int(hold.sum()),fit=reduced is not None,cycle_error=np.nan,separated=0)
            if reduced is not None and hold.any():
                f,g,ix,cycle = reduced
                row['cycle_error'] = cycle
                x,y = p[hold],q[hold]
                away = (cdist(x,p[~hold][ix]).min(axis=1)>=12) & (cdist(y,q[~hold][ix]).min(axis=1)>=12)
                good = away & (np.linalg.norm(project(x,f)-y,axis=1)<=8) & (np.linalg.norm(project(y,g)-x,axis=1)<=8)
                row['separated'] = apart(x[good],y[good],12)
            row['passed'] = bool(row['separated']>=2 and row['cycle_error']<=5.)
            detail[side+'_strips'] += int(row['passed'])
            folds.append(row)
    detail['passed'] = bool(detail['cycle'] and min(detail['left_strips'],detail['right_strips'])>=2)
    return detail,folds


def synthetic():
    mask = np.zeros((512,512),'uint8')
    cv2.ellipse(mask,(256,256),(110,195),0,0,360,1,-1)
    rng = np.random.default_rng(174)
    y,x = np.where(mask)
    ids = rng.choice(len(y),150,replace=False)
    p = np.column_stack((x[ids],y[ids])).astype('f')
    q = p+np.array([3,-4],'f')
    a = layout(mask)
    b = layout(np.roll(mask,(-4,3),axis=(0,1)))
    checks = []
    for label,v,w,expected in [('known_move',p,q,True),('shuffled',p,q[rng.permutation(len(p))],False),
                               ('single_strip',p[strip(p,a)==1],q[strip(p,a)==1],False)]:
        row,_ = inspect(v,w,a,b)
        assert row['passed'] == expected
        checks.append(dict(control=label,**row))
    pd.DataFrame(checks).to_csv(DEST/'synthetic.csv',index=False)


def data(role):
    def load(directory):
        return pd.read_csv(directory/f'{role}_predictions.csv',dtype=str).set_index('image_id')
    first,second = load(FRESH),load(TEXTURE)
    assert first.index.equals(second.index) and first.before.equals(second.before)
    base = first.before
    origin = {MODELS[0]:first.combined, MODELS[1]:second.rank_texture}
    true = None
    if role!='test':
        meta = pd.read_csv(FRESH/'photos.csv',dtype=str).set_index('image_id') if role in NEW else sources(role)
        true = meta.identity.loc[base.index]
    return base, origin, first.rare92, true


def proposals(base,labels):
    choices = []
    for _, assembled in labels.groupby(labels):
        original = list(base.loc[assembled.index].unique())
        if len(original)<2:
            continue
        members = [list(base.index[base==group]) for group in original]
        assert set(assembled.index)==set().union(*members)
        pairs = [tuple(sorted((a,b))) for i,j in combinations(range(len(original)),2) for a,b in product(members[i],members[j])]
        choices.append((original,pairs))
    return choices


def observations(role,keys,proposed):
    inside = [mask for mask,_ in masks_for(role,keys)]
    regions = {i:layout(inside[i]) for i in sorted({keys.get_loc(a) for pair in proposed for a in pair})}
    folder = FRESH/role if role in NEW else OUTPUT if role=='test' else PANELS/role
    scores,fold_rows = [],[]
    for detector in ('sift','aliked'):
        with np.load(folder/f'{detector}_matches.npz') as data:
            assert np.array_equal(data['image_ids'],keys)
            points,triples,edges = [data[k] for k in ('keypoints','matches','pairs')]
        ends = np.searchsorted(triples[:,0],np.arange(len(edges)+1))
        n = len(keys)
        for a,b in sorted(proposed):
            u,v = sorted([keys.get_loc(a),keys.get_loc(b)])
            index = n*u-u*(u+1)//2+v-u-1
            assert np.array_equal(edges[index],[u,v])
            h,j = triples[ends[index]:ends[index+1],1:].T
            p,q = points[u,h],points[v,j]
            x,y = np.clip(np.rint(p).astype(int),0,511).T
            xx,yy = np.clip(np.rint(q).astype(int),0,511).T
            ok = (inside[u][y,x]>0) & (inside[v][yy,xx]>0)
            row,folds = inspect(p[ok],q[ok],regions[u],regions[v])
            info = dict(role=role,a=a,b=b,left_image=keys[u],right_image=keys[v],detector=detector)
            scores.append(dict(**info,**row))
            fold_rows.extend(dict(**info,**r) for r in folds)
    return scores,fold_rows


def verified(directory):
    receipt = json.loads((directory/'kaggle_result.json').read_text())
    path = directory/receipt['fileName']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['downloaded_sha256']
    return pd.read_csv(path,dtype=str).set_index('image_id').cluster


def evaluation(role,base,branches,previous,true,scores):
    groups,rows,changes,history = [],[],[],[]
    indices = np.triu_indices(len(base),1)
    def all_pairs(labels):
        vals=labels.to_numpy()
        return vals[indices[0]]==vals[indices[1]]
    old = all_pairs(base)
    rare = all_pairs(previous)
    if true is None:
        main = verified(OUT/'63_salamander_pattern').loc[base.index]
        archive = verified(ROOT/'experiments/lizard_gps').loc[base.index]
        assert np.array_equal(old,all_pairs(main)) and np.array_equal(rare,all_pairs(archive))
    else:
        expected = all_pairs(true)
    by_detector = pd.DataFrame(scores).set_index(['a','b','detector']).sort_index()
    for branch, proposals_ in branches.items():
        for rule in ('original','cycle','passed'):
            predicted = base.copy()
            for original,pairs in proposals_:
                decision = all(rule=='original' or by_detector.loc[(a,b),rule].any() for a,b in pairs)
                groups.append(dict(role=role,branch=branch,rule=rule,groups='/'.join(original),size=len(pairs),accepted=decision))
                if decision:
                    predicted.loc[base.isin(original)] = original[0]
                    for a,b in pairs:
                        supported = [det for det in ('sift','aliked') if by_detector.loc[(a,b,det),'passed']]
                        changes.append(dict(role=role,branch=branch,rule=rule,a=a,b=b,
                                            correct=None if true is None else true.at[a]==true.at[b],
                                            identity=None if true is None or true.at[a]!=true.at[b] else true.at[a],
                                            in_92=previous.at[a]==previous.at[b],detectors='+'.join(supported)))
            new = all_pairs(predicted)
            assert not (old & ~new).any()
            added = new & ~old
            extra = added & ~rare
            detail = dict(role=role,branch=branch,rule=rule,added=int(added.sum()),extra_over_92=int(extra.sum()))
            if true is None:
                history.append(dict(**detail,distance_from_59704689=int((new!=old).sum()),distance_from_58882161=int((new!=rare).sum())))
            else:
                detail.update(correct=int((added&expected).sum()),extra_correct=int((extra&expected).sum()),
                              base_ari=adjusted_rand_score(true,base),delta=adjusted_rand_score(true,predicted)-adjusted_rand_score(true,base))
            rows.append(detail)
    return groups,rows,changes,history


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(174)
    synthetic()
    scores,folds,group_rows,results,added,history = [],[],[],[],[],[]
    seen = set()
    for role in ROLES:
        base, estimates, previous, true = data(role)
        if true is not None:
            assert not seen.intersection(true)
            seen.update(true)
        branches = {k:proposals(base,labels) for k,labels in estimates.items()}
        selected = set(pair for choices in branches.values() for _,pairs in choices for pair in pairs)
        progress,fold = observations(role,base.index,selected)
        scores.extend(progress)
        folds.extend(fold)
        groups,check,changes,archive = evaluation(role,base,branches,previous,true,progress)
        group_rows.extend(groups)
        results.extend(check)
        added.extend(changes)
        history.extend(archive)
        print(role,len(selected),'pairs inspected',flush=True)
    for name,value in [('detector_checks',scores),('strip_checks',folds),('group_decisions',group_rows),
                       ('evaluation',results),('accepted_pairs',added),('test_history',history)]:
        pd.DataFrame(value).to_csv(DEST/(name+'.csv'),index=False)
    detail = pd.DataFrame(added)
    decision = {}
    for branch in MODELS:
        fixed = detail[(detail.branch==branch) & (detail.rule=='passed')]
        held = fixed[fixed.role.isin(['holdout',*NEW])]
        novel = held[~held.in_92]
        candidate = fixed[(fixed.role=='test') & ~fixed.in_92]
        signatures = set(novel.loc[novel.role.isin(NEW) & novel.correct.eq(True),'detectors'])
        similar = bool(len(candidate) and candidate.detectors.isin(signatures).all())
        total, good = len(held), int(held.correct.eq(True).sum())
        animals = int(novel.identity.nunique())
        decision[branch] = dict(held_pairs=total, correct=good, additional_pairs=len(novel),
                                additional_correct=int(novel.correct.eq(True).sum()), additional_animals=animals,
                                novel_test_pairs=len(candidate), analogous_fresh_detectors=similar,
                                supported=bool(total and good/total>=.95 and animals>=3 and similar))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(pd.DataFrame(results).query("rule=='passed'").to_string(index=False),flush=True)


if __name__=='__main__':
    main()
