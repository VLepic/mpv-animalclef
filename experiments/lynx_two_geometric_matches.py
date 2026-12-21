"""Verify a cluster merge through independent photo pairs and group coverage."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import lynx_registered_fur as fur
from experiments import lynx_registered_fur_eval as rules
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_geometry_transfer import DEST as TRANSFER, ROLES
from experiments.lynx_geometry_transfer_eval import geometry_model
from experiments.pattern_clusters import audit

DEST = OUT/'117_lynx_two_geometric_matches'
METHODS = ('single','independent','covered')
KEYS = ['one','two','score','size','correct','helped','method','pair_count','size_one','size_two']


def group_scores(block,n_left,n_right):
    """Track whether two distinct edges have four distinct endpoints."""
    seen_left,seen_right = Counter(),Counter()
    independent = False
    result = {}
    for i,r in enumerate(block.sort_values('score',ascending=False).itertuples()):
        # A previous edge shares at most one endpoint with this distinct photo pair.
        independent |= i > seen_left[r.left]+seen_right[r.right]
        seen_left[r.left] += 1
        seen_right[r.right] += 1
        result.setdefault('single',r.score)
        if independent:
            result.setdefault('independent',r.score)
            if 2*len(seen_left)>=n_left and 2*len(seen_right)>=n_right:
                result['covered'] = r.score
                break
    return result


def proposals(pairs,base,model,truth):
    groups = base.groupby(base).groups
    sizes = base.value_counts()
    strong = pairs[pairs.inliers.ge(np.log1p(4)-1.e-6)].copy()
    one,two = [base.loc[strong[k]].to_numpy(dtype=str) for k in ('a','b')]
    flip = one>two
    strong['one'],strong['two'] = np.minimum(one.astype(object),two.astype(object)),np.maximum(one.astype(object),two.astype(object))
    strong['left'] = np.where(flip,strong.b,strong.a)
    strong['right'] = np.where(flip,strong.a,strong.b)
    a,b = strong.one.map(sizes),strong.two.map(sizes)
    strong = strong[strong.one.ne(strong.two) & a.between(2,12) & b.between(2,12) & (a*b).le(72)].copy()
    assert not strong.duplicated(['left','right']).any()
    if strong.empty:
        return pd.DataFrame(columns=KEYS)
    strong['score'] = model.predict_proba(strong[rules.FEATURES['geometry']])[:,1]
    output = []
    for (one,two),block in strong.groupby(['one','two']):
        left,right = groups[one],groups[two]
        scores = group_scores(block,len(left),len(right))
        correct,helped = None,()
        if truth:
            y1,y2 = META.identity.loc[left].to_numpy(),META.identity.loc[right].to_numpy()
            same = y1[:,None]==y2
            correct,helped = int(same.sum()),tuple(sorted(set(y1[same.any(1)])))
        for method,score in scores.items():
            output.append(dict(one=one,two=two,score=score,size=len(left)*len(right),correct=correct,
                               helped=helped,method=method,pair_count=len(block),size_one=len(left),size_two=len(right)))
    return pd.DataFrame(output,columns=KEYS)


def reciprocal(frame):
    if frame.empty:
        return frame
    names = frame[['one','two','score']]
    bids = pd.concat([names,names.rename(columns={'one':'two','two':'one'})],ignore_index=True)
    high = bids[bids.score.eq(bids.groupby('one').score.transform('max'))]
    unique = high[~high.one.duplicated(keep=False)].set_index('one').two
    return frame[frame.one.map(unique).eq(frame.two)&frame.two.map(unique).eq(frame.one)]


def inputs():
    for role,base in fur.parents().items():
        if role!='train':
            yield role,base,pd.read_csv(fur.DEST/f'{role}_pairs.csv.gz')
    for role in ROLES:
        base = pd.read_csv(TRANSFER/f'{role}_bases.csv',dtype={'planned':str}).set_index('image_id').planned
        yield role,base,pd.read_csv(TRANSFER/f'{role}_pairs.csv.gz')


def main():
    model = geometry_model()
    inventories,metrics,links,thresholds = [],[],[],{}
    for role,base,frame in inputs():
        by_method = proposals(frame,base,model,role!='test')
        groups = base.groupby(base).groups
        out = pd.DataFrame({'planned':base})
        for method in METHODS:
            options = by_method[by_method.method.eq(method)].copy()
            mutual = reciprocal(options)
            options['reciprocal'] = options.index.isin(mutual.index)
            inventories.append(options.assign(role=role))
            if role=='cal':
                thresholds[method] = rules.calibrate(mutual)
            rule = thresholds[method]
            use = mutual[mutual.score.ge(rule['threshold'])] if rule else mutual.iloc[:0]
            pred = base.copy()
            for r in use.itertuples():
                pred.loc[groups[r.two]] = r.one
                for a in groups[r.one]:
                    for b in groups[r.two]:
                        correct = None if role=='test' else META.identity.at[a]==META.identity.at[b]
                        links.append(dict(role=role,method=method,one=r.one,two=r.two,a=min(a,b),b=max(a,b),
                                          correct=correct))
            out[method] = pred
            truth = None if role=='test' else META.identity.loc[base.index].to_numpy()
            stats = audit(base.to_numpy(),pred.to_numpy(),truth)
            assert stats['removed']==0 and stats['added']==use['size'].sum()
            if truth is not None:
                stats['base_ari'] = adjusted_rand_score(truth,base)
                stats['delta'] = stats['ari']-stats['base_ari']
            metrics.append(dict(role=role,method=method,candidate_groups=len(options),reciprocal=len(mutual),
                                proposed_pairs=int(mutual['size'].sum()),merged=len(use),**stats))
        out.to_csv(DEST/f'{role}_predictions.csv')
    reports = pd.DataFrame(metrics)
    edges = pd.DataFrame(links,columns=['role','method','one','two','a','b','correct'])
    votes = pd.concat(inventories,ignore_index=True)
    votes.to_csv(DEST/'proposals.csv',index=False)
    reports.to_csv(DEST/'evaluation.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    (DEST/'calibration.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    earlier = pd.read_csv(fur.DEST/'added_pairs.csv')
    earlier = earlier[earlier.base.eq('planned')&earlier.method.eq('geometry')]
    additional = pd.read_csv(TRANSFER/'added_pairs.csv')
    earlier = pd.concat([earlier,additional[additional.base.eq('planned')]],ignore_index=True)
    def keys(table):
        return set(table[['a','b']].itertuples(index=False,name=None))
    ref = keys(earlier[earlier.role.ne('test')])
    ref_test = keys(earlier[earlier.role.eq('test')])
    main_edges = edges[edges.method.eq('covered')]
    on_test = main_edges[main_edges.role.eq('test')]
    held = main_edges[~main_edges.role.isin(['cal','test'])]
    new = keys(held[held.correct.eq(True)])-ref
    sizes = held.groupby(['role','one','two']).correct.agg(['all','size'])
    biggest = int(sizes.loc[sizes['all'],'size'].max()) if sizes['all'].any() else 0
    biggest_test = int(on_test.groupby(['one','two']).size().max()) if len(on_test) else 0
    measurements = reports[reports.method.eq('covered') & ~reports.role.isin(['cal','test'])].set_index('role')
    criteria = dict(new_test=len(keys(on_test)-ref_test),new_correct=len(new),
                    distinct_correct_individuals=META.identity.loc[held.loc[held.correct.eq(True),'a']].nunique(),
                    positive_panels=int(measurements.delta.gt(0).sum()),any_new_panel=bool(measurements.loc[list(ROLES),'delta'].max()>0),
                    lowest_delta=float(measurements.delta.min()),precision_each=bool((measurements.correct_added>=.95*measurements.added).all()),
                    biggest_correct=biggest,biggest_test=biggest_test)
    approved = (criteria['new_test']>0 and criteria['new_correct']>=3 and criteria['distinct_correct_individuals']>=3
                and criteria['positive_panels']>=2 and criteria['any_new_panel'] and criteria['lowest_delta']>=0
                and criteria['precision_each'] and biggest_test<=biggest)
    if approved:
        parent = fur.PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(parent.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(parent).set_index('image_id').loc[pred.index,'cluster'].equals(pred.planned)
        export(parent,{'LynxID2025':pred.covered},DEST,filename='rysi_dve_nezavisle_shody_srsti.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(**criteria,exported=approved),indent=2)+'\n')
    print(reports[reports.method.eq('covered')].to_string(index=False),thresholds,criteria)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
