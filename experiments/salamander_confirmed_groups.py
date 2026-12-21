"""Verify every member of same-view group joins proposed by independent partitions."""
import itertools
import json
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.post40.salamanders import alignment
from experiments.graphs import META,OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_same_view import DEST as SOURCE

DEST = OUT/'141_salamander_confirmed_groups'
VOTES = {'control':['combined'],'consensus':['spots','combined','adapted']}


@lru_cache(maxsize=None)
def registered(a,b):
    (dice,iou,_,name),matches = alignment(a,b)
    # The original verifier can prefer the unadjusted body axis. Its pigment
    # overlap is then measured there; matches still describe direct SIFT support.
    return max(0.,float(dice)),float(iou),int(matches)


def candidates(frame,methods,raw,ids,role):
    where = {}
    groups = frame.groupby('before',sort=True).groups
    for name,idx in groups.items():
        local = frame.loc[idx,methods]
        view = META.orientation.loc[idx]
        if view.nunique()!=1 or view.iloc[0] not in ('top','right') or local.nunique().max()>1:
            continue
        key = (view.iloc[0],*local.iloc[0].to_list())
        where.setdefault(key,[]).append(name)
    rows = []
    for only in where.values():
        for one,two in itertools.combinations(only,2):
            x,y = groups[one],groups[two]
            spots = raw[np.ix_(ids.get_indexer(x),ids.get_indexer(y))].astype('f')
            shape = np.array([registered(int(min(a,b)),int(max(a,b))) for a in x for b in y]).reshape(len(x),len(y),3)
            dice,iou,count = shape.transpose(2,0,1)
            scores = dice*np.sqrt(iou.clip(0))*(-np.expm1(-count/6.))
            def coverage(matrix):
                return min(float(matrix.max(axis=0).min()),float(matrix.max(axis=1).min()))
            truth = None if role=='test' else META.identity.loc[x].to_numpy()[:,None]==META.identity.loc[y].to_numpy()
            names = () if truth is None else tuple(sorted(set(META.identity.loc[x[truth.any(axis=1)]])))
            rows.append(dict(one=one,two=two,pairs=len(x)*len(y),correct=None if truth is None else int(truth.sum()),
                             animals=names,spots=coverage(spots),registered=coverage(scores)))
    return pd.DataFrame(rows,columns=['one','two','pairs','correct','animals','spots','registered'])


def reciprocal(table,key):
    t = table[table[key]>0].copy()
    rev = t.rename(columns={'one':'two','two':'one'})
    all_ = pd.concat([t,rev])
    high = all_[all_[key].eq(all_.groupby('one')[key].transform('max'))]
    best = high[~high.one.duplicated(keep=False)].set_index('one').two
    return t[t.one.map(best).eq(t.two)&t.two.map(best).eq(t.one)].sort_values(key,ascending=False)


def calibrate(table,key):
    options = []
    for cut in np.unique(table[key]):
        used = table[table[key]>=cut]
        correct,total = int(used.correct.sum()),int(used.pairs.sum())
        animals = set().union(*used.animals)
        if correct>=.90*total and len(animals)>=2:
            options.append((correct,correct/total,float(cut)))
    return max(options)[-1] if options else None


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(141)
    rows,raw,_ = load()
    stats,decisions,edges,limits = [],[],[],{}
    for fold in ('new0','new1','original'):
        limits[fold] = {}
        for role in ('cal','eval','test'):
            frame = pd.read_csv(SOURCE/f'{fold}_{role}_predictions.csv',dtype={'before':str}).set_index('image_id')
            base = frame.before
            groups = base.groupby(base).groups
            y = None if role=='test' else META.identity.loc[base.index]
            for name,methods in VOTES.items():
                table = candidates(frame,methods,raw,rows.index,role)
                for key in ('spots','registered'):
                    mode = name+'_'+key
                    t = reciprocal(table,key)
                    if role=='cal':
                        limits[fold][mode] = calibrate(t,key)
                    cut = limits[fold][mode]
                    chosen = t.iloc[:0] if cut is None else t[t[key]>=cut]
                    pred = base.copy()
                    for obj in chosen.itertuples():
                        pred.loc[groups[obj.two]] = obj.one
                        edges.extend(dict(fold=fold,role=role,method=mode,a=min(a,b),b=max(a,b),
                                          correct=None if y is None else y.at[a]==y.at[b],
                                          outside=None if y is None else not (META.known_in_gallery.at[a] or META.known_in_gallery.at[b]))
                                     for a in groups[obj.one] for b in groups[obj.two])
                    decisions.append(table.assign(fold=fold,role=role,method=mode,mutual=table.index.isin(t.index),accepted=table.index.isin(chosen.index)))
                    info = audit(base.to_numpy(),pred.to_numpy(),None if y is None else y.to_numpy())
                    assert info['removed']==0 and info['added']==chosen.pairs.sum()
                    if y is not None:
                        info.update(delta=info['ari']-adjusted_rand_score(y,base))
                    stats.append(dict(fold=fold,role=role,method=mode,possible=len(table),merges=len(chosen),**info))
    stats = pd.DataFrame(stats)
    accepted = pd.concat(decisions,ignore_index=True)
    links = pd.DataFrame(edges,columns=['fold','role','method','a','b','correct','outside'])
    stats.to_csv(DEST/'evaluation.csv',index=False)
    accepted.to_csv(DEST/'groups.csv',index=False)
    links.to_csv(DEST/'added_pairs.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(limits,indent=2)+'\n')
    def edge_set(f):
        return set(f[['a','b']].itertuples(index=False,name=None))
    result = {}
    for mode in stats.method.unique():
        sel = stats[(stats.role=='eval')&(stats.method==mode)]
        test = links[(links.role=='test')&(links.method==mode)]
        agreed = set.intersection(*(edge_set(test[test.fold.eq(k)]) for k in limits))
        outside = len(edge_set(links[links.role.eq('eval')&links.method.eq(mode)&links.correct.eq(True)&links.outside.eq(True)]))
        result[mode] = dict(confirmed_test_pairs=len(agreed),correct_new_individual_pairs=outside,
                            passes_screen=bool(sel.delta.gt(0).all() and (sel.correct_added>=.90*sel.added).all() and outside and agreed))
    (DEST/'decision.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
