"""Transfer a frozen geometric match rule and measure each group merge."""
import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments import lynx_registered_fur as fur
from experiments import lynx_registered_fur_eval as rules
from experiments.competition_graph import export
from experiments.graphs import META
from experiments.lynx_geometry_transfer import DEST, ROLES
from experiments.pattern_clusters import audit

METHOD = 'geometry'


def compute_pairs():
    cv2.setNumThreads(1)
    ids,fur.START,fur.XY,fur.DESC,pixels,fur.SEEN = fur.prepare()
    fur.GRAY = pixels.astype('f')
    matrices = fur.gallery(ids,fur.START,fur.DESC,fur.parents()['train'].index)
    photos = pd.read_csv(DEST/'panels.csv')
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as workers:
        for role in ROLES:
            keys = pd.Index(photos.loc[photos.panel.eq(role),'image_id'])
            edges = fur.shortlist(keys,ids,matrices)
            direct = np.stack(list(workers.map(fur.verify,edges,chunksize=48)))
            i,j = np.array(edges).T
            result = pd.DataFrame({'a':ids[i],'b':ids[j],**{k:m[i,j] for k,m in matrices.items()}})
            result[fur.FKEYS] = direct
            result.to_csv(DEST/f'{role}_pairs.csv.gz',index=False)
            print(role,len(edges),'candidate pairs',flush=True)


def apply_rule(base,frame,model,cut):
    ranked = rules.shortlist(frame,model,METHOD,base,truth=False)
    keep = ranked[ranked.score.ge(cut)].copy()
    members = base.groupby(base).groups
    predicted = base.copy()
    pairs = []
    for r in keep.itertuples():
        predicted.loc[members[r.two]] = r.one
        pairs.extend((r.one,r.two,min(a,b),max(a,b)) for a in members[r.one] for b in members[r.two])
    assert len(set(keep.one)|set(keep.two))==2*len(keep)
    changes = pd.DataFrame(pairs,columns=['one','two','a','b'])
    assert len(changes)==keep['size'].sum() and not changes.duplicated(['a','b']).any()
    return predicted,keep,changes


def geometry_model():
    train = pd.read_csv(fur.DEST/'train_pairs.csv.gz')
    truth = META.identity.loc[train.a].to_numpy()==META.identity.loc[train.b].to_numpy()
    return make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(train[rules.FEATURES[METHOD]],truth)


def main():
    model = geometry_model()
    cut = float(pd.read_csv(fur.DEST/'calibration.csv',dtype={'threshold':str}).set_index('method').at[METHOD,'threshold'])
    assert cut==0.9928135905001882
    old = pd.read_csv(fur.DEST/'added_pairs.csv')
    old = old[old.base.eq('planned')&old.method.eq(METHOD)]
    seen = set(old.loc[old.role.ne('test'),['a','b']].itertuples(index=False,name=None))
    expected = set(old.loc[old.role.eq('test'),['a','b']].itertuples(index=False,name=None))
    src = fur.PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
    test = pd.read_csv(fur.DEST/'test_predictions.csv').set_index('image_id')
    assert pd.read_csv(src).set_index('image_id').loc[test.index,'cluster'].equals(test.planned)
    test_pred,moves,edges = apply_rule(test.planned,pd.read_csv(fur.DEST/'test_pairs.csv.gz'),model,cut)
    assert test.planned_geometry.equals(test_pred) and len(moves)==6 and len(expected)==13
    assert set(edges[['a','b']].itertuples(index=False,name=None))==expected
    metrics,changes,sensitivity = [],[],[]
    for role in ROLES:
        frame = pd.read_csv(DEST/f'{role}_pairs.csv.gz')
        bases = pd.read_csv(DEST/f'{role}_bases.csv',dtype=str).set_index('image_id')
        bases.index = bases.index.astype(int)
        y = META.identity.loc[bases.index]
        for label in ('parent','planned'):
            base = bases[label]
            pred,keep,added = apply_rule(base,frame,model,cut)
            added['correct'] = META.identity.loc[added.a].to_numpy()==META.identity.loc[added.b].to_numpy()
            added['identity_a'] = META.identity.loc[added.a].to_numpy()
            added['identity_b'] = META.identity.loc[added.b].to_numpy()
            added['already_in_114'] = [(a,b) in seen for a,b in added[['a','b']].itertuples(index=False,name=None)]
            changes.append(added.assign(role=role,base=label))
            measures = audit(base.to_numpy(),pred.to_numpy(),y.to_numpy())
            assert measures['removed']==0 and measures['correct_added']==added.correct.sum() and measures['added']==len(added)
            original_ari = adjusted_rand_score(y,base)
            metrics.append(dict(role=role,base=label,photos=len(y),moves=len(keep),**measures,
                                base_ari=original_ari,delta=measures['ari']-original_ari))
            for r in keep.itertuples():
                reverted = pred.copy()
                reverted.loc[base.eq(r.two)] = r.two
                sensitivity.append(dict(role=role,base=label,one=r.one,two=r.two,score=r.score,
                                        size_one=int(base.eq(r.one).sum()),size_two=int(base.eq(r.two).sum()),
                                        remaining_delta=adjusted_rand_score(y,reverted)-original_ari))
            bases[label+'_geometry'] = pred
        bases.to_csv(DEST/f'{role}_predictions.csv')
    metrics = pd.DataFrame(metrics)
    edits = pd.concat(changes,ignore_index=True)
    metrics.to_csv(DEST/'evaluation.csv',index=False)
    edits.to_csv(DEST/'added_pairs.csv',index=False)
    pd.DataFrame(sensitivity,columns=['role','base','one','two','score','size_one','size_two','remaining_delta']).to_csv(
        DEST/'sensitivity.csv',index=False)
    known = pd.read_csv(fur.DEST/'evaluation.csv')
    previous_delta = known.loc[known.base.eq('planned')&known.method.eq(METHOD)&known.role.ne('test'),'delta']
    stats = metrics[metrics.base.eq('planned')]
    edits = edits[edits.base.eq('planned') & edits.correct.astype(bool)]
    correct_groups = edits.groupby(['role','one','two']).size()
    new = edits[~edits.already_in_114.astype(bool)]
    criteria = dict(positive_each=bool(stats.delta.gt(0).all()),precision_each=bool((stats.correct_added>=.95*stats.added).all()),
                    three_individuals=edits.identity_a.nunique()>=3,
                    two_merges_without_largest=len(correct_groups)>=3,
                    earlier_nonnegative=bool(previous_delta.min()>=0),new_correct_link=len(new)>0)
    exportable = all(criteria.values())
    report = dict(cut=cut,reproduced_test_pairs=len(expected),reproduced_test_merges=len(moves),new_correct=len(new),
                  distinct_correct_individuals=edits.identity_a.nunique(),criteria=criteria,exported=exportable)
    if exportable:
        export(src,{'LynxID2025':test_pred},DEST,filename='rysi_pripojeni_a_geometricka_shoda_srsti.csv')
    (DEST/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(metrics.to_string(index=False),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs',action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2,user_api='blas'):
        if args.pairs:
            compute_pairs()
        else:
            main()
