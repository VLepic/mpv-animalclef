"""Use co-clustering votes and identity-disjoint calibration to evaluate lynx splits."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.competition_graph import export
from experiments.graphs import META
from experiments.lynx_conflicting_gallery import blocks, geometry, large_groups
from experiments.lynx_geometry_transfer_eval import geometry_model
from experiments.lynx_registered_fur import PANEL
from experiments.lynx_resampled_groups import DEST, ENCODERS, cases
from experiments.pattern_clusters import audit

GRID = np.arange(40,100,5)/100
MODES = ('miew','both')


def coassignment(keys,draws):
    seen = np.zeros((len(keys),len(keys)),np.uint8)
    same = np.zeros((2,len(keys),len(keys)),np.uint8)
    different = np.zeros_like(same)
    for _,v in draws[draws.original].groupby('rep'):
        index = keys.get_indexer(v.image_id)
        assert index.min()>=0 and len(set(index))==len(index)
        pos = np.ix_(index,index)
        seen[pos] += 1
        for i,col in enumerate(ENCODERS):
            ids = v[col].to_numpy()
            valid = (ids[:,None]>=0)&(ids[None,:]>=0)
            eq = ids[:,None]==ids
            same[i][pos] += valid&eq
            different[i][pos] += valid&~eq
    assert np.all(np.diag(seen)==8) and seen.min()>=6 and (same+different<=seen).all()
    return same/seen,different/seen


def branches(distance):
    n = len(distance)
    tree = linkage(squareform(distance,checks=False),method='average')
    nodes = {i:np.array([i]) for i in range(n)}
    for i,(l,r,_,_) in enumerate(tree):
        merged = np.sort(np.r_[nodes[int(l)],nodes[int(r)]])
        nodes[i+n] = merged
        if 2<=len(merged)<=min(12,n//2):
            yield merged


def candidates(base,role,geometry_model_):
    draws = pd.read_csv(DEST/f'{role}_resamples.csv.gz')
    same,diff = coassignment(base.index,draws)
    protected = geometry(role,geometry_model_)
    options,locations = [],{}
    for group,keys in large_groups(base).items():
        idx = base.index.get_indexer(keys)
        one = same[:,idx][:,:,idx]
        two = diff[:,idx][:,:,idx]
        distance = .5*(1+two.mean(axis=0)-one.mean(axis=0))
        np.fill_diagonal(distance,0.)
        locked = blocks(keys,protected)
        view = META.orientation.loc[keys].to_numpy()
        for branch in branches(distance):
            other = np.setdiff1d(np.arange(len(keys)),branch)
            compatible = view[branch,None]==view[other]
            flanks = np.isin(view[branch],['left','right'])
            if not (flanks & compatible.any(axis=1)).all():
                continue
            if np.intersect1d(locked[branch],locked[other]).size:
                continue
            score = {}
            for name,v,w in zip(ENCODERS,one,two,strict=True):
                friend = v[np.ix_(branch,branch)].copy()
                np.fill_diagonal(friend,0.)
                away = w[np.ix_(branch,other)]
                score[name+'_friend'] = friend.max(axis=1).mean()
                score[name+'_split'] = away.mean()
                score[name+'_flank'] = away[compatible].mean()
                score[name] = min(score[name+'_friend'],score[name+'_split'],score[name+'_flank'])
            key = len(options)
            locations[key] = keys[branch]
            correct = None if role=='test' else int((META.identity.loc[keys[branch]].to_numpy()[:,None]!=
                                                     META.identity.loc[keys[other]].to_numpy()).sum())
            options.append(dict(group=group,key=key,images=len(keys),detached=len(branch),removed=len(branch)*len(other),
                                correct=correct,**score,both=min(score['miew'],score['lora_texture'])))
    header = ['group','key','images','detached','removed','correct',*[c+s for c in ENCODERS for s in ('_friend','_split','_flank','')],
              'both']
    return pd.DataFrame(options,columns=header),locations


def evaluate(role,base,options,locations,method,cut):
    chosen = options[options[method].ge(cut)] if cut is not None else options.iloc[:0]
    chosen = chosen.sort_values([method,'removed','key'],ascending=[False,True,True],kind='stable').drop_duplicates('group')
    pred = base.copy()
    for r in chosen.itertuples():
        pred.loc[locations[r.key]] = str(r.group)+'_deleni120'
    truth = None if role=='test' else META.identity.loc[base.index]
    results = audit(base.to_numpy(),pred.to_numpy(),truth.to_numpy() if truth is not None else None)
    assert results['added']==0 and results['removed']==chosen.removed.sum()
    if truth is not None:
        results['base_ari'] = adjusted_rand_score(truth,base)
        results['delta'] = results['ari']-results['base_ari']
        assert results['wrong_removed']==chosen.correct.sum()
    return dict(cut=cut,decisions=len(chosen),**results),pred,chosen


def main():
    bases = cases()
    model = geometry_model()
    selections = {role:candidates(base,role,model) for role,base in bases.items()}
    pd.concat([frame.assign(role=r) for r,(frame,_) in selections.items()]).to_csv(DEST/'candidates.csv',index=False)
    pd.DataFrame([dict(role=r,key=k,image_id=i) for r,(_,loc) in selections.items() for k,v in loc.items() for i in v]
                 ).to_csv(DEST/'branch_members.csv',index=False)
    limits,calibration = {},[]
    for role in ('panel_a','panel_b'):
        limits[role] = {}
        for method in MODES:
            reports = []
            for cut in GRID:
                result,_,_ = evaluate(role,bases[role],*selections[role],method,cut)
                reports.append(result)
                calibration.append(dict(role=role,method=method,**result))
            fit = [v for v in reports if v['decisions']>=2 and v['delta']>0 and v['wrong_removed']>=.9*v['removed']]
            limits[role][method] = max(fit,key=lambda v:(v['wrong_removed'],v['cut']))['cut'] if fit else None
    pd.DataFrame(calibration).to_csv(DEST/'calibration.csv',index=False)
    limits['transfer'] = {}
    for name in MODES:
        vals = [limits[r][name] for r in ('panel_a','panel_b')]
        limits['transfer'][name] = max(vals) if None not in vals else None
    (DEST/'thresholds.json').write_text(json.dumps(limits,indent=2)+'\n')
    metrics,moves,edges = [],[],[]
    for role,base in bases.items():
        output = pd.DataFrame({'planned':base})
        for method in MODES:
            thresholds = {'diagnostic':.6,'transfer':limits['transfer'][method]}
            if role in ('panel_a','panel_b'):
                other = 'panel_a' if role=='panel_b' else 'panel_b'
                thresholds['crossfit'] = limits[other][method]
            for source,cut in thresholds.items():
                result,pred,chosen = evaluate(role,base,*selections[role],method,cut)
                metrics.append(dict(role=role,method=method,source=source,**result))
                moves.append(chosen.assign(role=role,method=method,source=source))
                output[method+'_'+source] = pred
                groups = base.groupby(base).groups
                for r in chosen.itertuples():
                    keys = selections[role][1][r.key]
                    rest = groups[r.group].difference(keys)
                    for a in keys:
                        for b in rest:
                            edges.append(dict(role=role,method=method,source=source,key=r.key,a=min(a,b),b=max(a,b),
                                              correct=None if role=='test' else META.identity.at[a]!=META.identity.at[b]))
        output.to_csv(DEST/f'{role}_predictions.csv')
    metrics = pd.DataFrame(metrics)
    moves = pd.concat(moves,ignore_index=True)
    metrics.to_csv(DEST/'evaluation.csv',index=False)
    moves.to_csv(DEST/'decisions.csv',index=False)
    pd.DataFrame(edges,columns=['role','method','source','key','a','b','correct']).to_csv(DEST/'removed_pairs.csv.gz',index=False)
    results = metrics[metrics.method.eq('both') & metrics.source.eq('transfer')].set_index('role')
    local = results.drop(index='test')
    cross = metrics[metrics.method.eq('both') & metrics.source.eq('crossfit')]
    edits = moves[moves.method.eq('both') & moves.source.eq('transfer')]
    valid = edits[edits.role.ne('test') & edits.correct.eq(edits.removed)]
    proposed = edits[edits.role.eq('test')]
    approved = (len(proposed)>0 and len(valid)>0 and cross.delta.min()>0 and (cross.wrong_removed>=.9*cross.removed).all()
                and results.at['mixed','delta']>0 and local.delta.min()>=0 and (local.wrong_removed>=.9*local.removed).all()
                and proposed.removed.max()<=valid.removed.max())
    if approved:
        src = PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(src).set_index('image_id').loc[pred.index,'cluster'].equals(pred.planned)
        export(src,{'LynxID2025':pred.both_transfer},DEST,filename='rysi_deleni_opakovanym_shlukovanim.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(approved),test_splits=len(proposed),
                                                     crossfit_min_delta=float(cross.delta.min())),indent=2)+'\n')
    print(metrics[metrics.method.eq('both')].to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
