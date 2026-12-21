"""Re-estimate an existing partition from MiewID evidence on body and background."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.graphs import META,OUT
from experiments.lynx_conflicting_gallery import panels
from experiments.lynx_masked_miew import DEST
from experiments.lynx_registered_fur import parents
from experiments.pattern_clusters import audit

INPUTS = {'whole':['whole'],'crop':['whole','crop'],'masked':['whole','crop','body','scene'],
          'adapted':['whole','crop','body','scene','adapted']}
CUTS = [.03,.05,.08,.12,.17,.23,.30,.38,.45,.5,.55,.62,.7,.78,.85,.9,.95,.97,.99]
METHODS = ('recluster','split','merge')


def make_pairs(base,ids,data):
    pos = ids.get_indexer(base.index)
    assert (pos>=0).all()
    a,b = np.triu_indices(len(pos),1)
    valid = data['valid'][pos]
    eligible = valid[a]&valid[b]
    view = META.orientation.loc[base.index].fillna('').to_numpy()
    flank = np.isin(view,['left','right'])
    group = base.to_numpy()
    table = pd.DataFrame(dict(same_group=group[a]==group[b],
                              same_flank=flank[a]&flank[b]&(view[a]==view[b]),
                              opposite=flank[a]&flank[b]&(view[a]!=view[b])))
    for name in INPUTS['adapted']:
        v = data[name][pos]
        sim = (v @ v.T).clip(-1,1)
        np.fill_diagonal(sim,-np.inf)
        if name!='whole':
            sim[:,~valid] = -np.inf
        kth = np.partition(sim,-5,axis=1)[:,-5]
        table[name] = sim[a,b]
        table[name+'_margin'] = sim[a,b]-np.maximum(kth[a],kth[b])
    return table,eligible


def columns(method):
    return ['same_group','same_flank','opposite']+[c for n in INPUTS[method] for c in (n,n+'_margin')]


def ranking(role,base,data,eligible,known):
    a,b = np.triu_indices(len(base),1)
    y = META.identity.loc[base.index].to_numpy()
    orient = META.orientation.loc[base.index].fillna('').to_numpy()
    isnew = ~pd.Series(y).isin(known).to_numpy()
    out = []
    for cohort,ids_ok in [('all',np.ones(len(y),bool)),('outside_gallery',isnew)]:
        for side,orient_ok in [('all',np.ones(len(a),bool)),('same_flank',orient[a]==orient[b]),('opposite',orient[a]!=orient[b])]:
            if side!='all':
                orient_ok &= np.isin(orient[a],['left','right']) & np.isin(orient[b],['left','right'])
            keep = eligible & ids_ok[a]&ids_ok[b]&orient_ok
            left,right = a[keep],b[keep]
            target = y[left]==y[right]
            if not target.any() or target.all():
                continue
            participants = np.unique(np.r_[left[target],right[target]])
            for name in INPUTS['adapted']:
                scores = data[name].to_numpy()[keep]
                m = np.full((len(y),len(y)),-np.inf,dtype=np.float32)
                m[left,right] = m[right,left] = scores
                pred = m[participants].argmax(axis=1)
                out.append(dict(role=role,cohort=cohort,view=side,method=name,photos=len(y),pairs=len(scores),positives=int(target.sum()),
                                ap=average_precision_score(target,scores),queries=len(participants),hits=int((y[participants]==y[pred]).sum())))
    return out


def partition(base,pred,mode):
    if mode=='recluster':
        return pred
    if mode=='split':
        return np.unique(np.stack((base,pred),axis=1),axis=0,return_inverse=True)[1]
    # The connected bipartite graph gives the least common coarsening.
    offset = base.max()+1
    graph = coo_matrix((np.ones(len(base)),(base,pred+offset)),shape=(offset+pred.max()+1,)*2)
    _,components = connected_components(graph,directed=False)
    return components[base]


def choose(tree,base,y,name):
    baseline = adjusted_rand_score(y,base)
    records = [dict(method=name,mode='parent',cut=None,ari=baseline,pair_edits=0)]
    a,b = np.triu_indices(len(base),1)
    same = base[a]==base[b]
    for cut in CUTS:
        clusters = fcluster(tree,1-cut,criterion='distance')
        for mode in METHODS:
            p = partition(base,clusters,mode)
            records.append(dict(method=name,mode=mode,cut=cut,ari=adjusted_rand_score(y,p),
                                pair_edits=int((same!=(p[a]==p[b])).sum())))
    order = sorted(records,key=lambda r:(-r['ari'],r['pair_edits']))
    return order[0],records


def main():
    with np.load(DEST/'vectors.npz') as data:
        features = dict(data)
    ids = pd.Index(features.pop('ids'))
    for k in INPUTS['adapted']:
        assert np.isfinite(features[k]).all() and np.allclose(np.linalg.norm(features[k],axis=1),1,atol=.0002)
    cases = parents()|panels()
    known = set(META.loc[META.dataset.eq('LynxID2025')&META.role.eq('gallery'),'identity'])
    dev = [set(META.identity.loc[cases[k].index]) for k in ('train','cal')]
    assert dev[0].isdisjoint(dev[1]) and all((dev[0]|dev[1]).isdisjoint(META.identity.loc[b.index])
                                             for k,b in cases.items() if k not in ('train','cal','test'))
    fit,validfit = make_pairs(cases['train'],ids,features)
    labels = META.identity.loc[cases['train'].index].to_numpy()
    a,b = np.triu_indices(len(labels),1)
    target = labels[a]==labels[b]
    models = {}
    coefs = []
    for name in INPUTS:
        usable = validfit if name!='whole' else np.ones(len(fit),bool)
        cols = columns(name)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(fit.loc[usable,cols],target[usable])
        models[name] = model
        coefs.extend(dict(method=name,feature=c,standardized_coefficient=float(v)) for c,v in zip(cols,model[-1].coef_[0],strict=True))
    joblib.dump(models,DEST/'pair_models.joblib')
    pd.DataFrame(coefs).to_csv(DEST/'coefficients.csv',index=False)
    results,raw,cal,sensitivity,limits = [],[],[],[],{}
    for role,base in cases.items():
        print('partition',role,len(base),flush=True)
        frame,valid = (fit,validfit) if role=='train' else make_pairs(base,ids,features)
        y = META.identity.loc[base.index].to_numpy() if role!='test' else None
        if y is not None:
            raw.extend(ranking(role,base,frame,valid,known))
        if role=='train':
            continue
        base_code = pd.factorize(base)[0]
        prior_scores = models['whole'].predict_proba(frame[columns('whole')])[:,1]
        output = base.to_frame('before')
        for name,model in models.items():
            score = prior_scores.copy()
            if name!='whole':
                score[valid] = model.predict_proba(frame.loc[valid,columns(name)])[:,1]
            tree = linkage(1-score,method='average')
            if role=='cal':
                choice,table = choose(tree,base_code,y,name)
                cal.extend(table)
                limits[name] = {k:choice[k] for k in ('mode','cut')}
            mode,cut = limits[name]['mode'],limits[name]['cut']
            pred = base_code if mode=='parent' else partition(base_code,fcluster(tree,1-cut,criterion='distance'),mode)
            info = audit(base_code,pred,y)
            if y is not None:
                info['base_ari'] = adjusted_rand_score(y,base_code)
                info['delta'] = info['ari']-info['base_ari']
                for identity in np.unique(y):
                    keep = y!=identity
                    remaining = adjusted_rand_score(y[keep],pred[keep])-adjusted_rand_score(y[keep],base_code[keep])
                    sensitivity.append(dict(role=role,method=name,omitted=identity,delta=remaining))
            results.append(dict(role=role,method=name,mode=mode,cut=cut,**info))
            output[name] = pred
        output.to_csv(DEST/f'{role}_predictions.csv')
    stats = pd.DataFrame(results)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(raw).to_csv(DEST/'retrieval.csv',index=False)
    pd.DataFrame(cal).to_csv(DEST/'calibration.csv',index=False)
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(DEST/'sensitivity.csv',index=False)
    (DEST/'choices.json').write_text(json.dumps(limits,indent=2)+'\n')
    comparisons = {'masked':'crop','adapted':'masked'}
    decision = {}
    for method,control in comparisons.items():
        sel = stats[(stats.method==method)&~stats.role.isin(['cal','test'])].set_index('role')
        compare = stats[stats.method.eq(control)].set_index('role')
        both = ['panel_a','panel_b']
        required = both+['mixed','unseen']
        competition = stats[(stats.method==method)&(stats.role=='test')].iloc[0]
        marked = (sel.added+sel.removed)/np.array([len(cases[k])*(len(cases[k])-1)/2 for k in sel.index])
        observed = marked[['mixed',*both]].max()
        fraction = (competition.added+competition.removed)/(len(cases['test'])*(len(cases['test'])-1)/2)
        ab = compare.loc[both,'delta'].mean()
        sufficient = (sel.loc[required,'delta'].gt(0).all() and sel.delta.min()>=-.001 and sel.loc[both,'delta'].mean()>ab
                      and fraction<=observed and fraction>0)
        decision[method] = dict(passes=bool(sufficient),min_required_delta=float(sel.loc[required,'delta'].min()),
                                test_changed_fraction=float(fraction),largest_local_changed_fraction=float(observed),
                                min_leave_one_out_required=float(sensitivity[sensitivity.method.eq(method)&sensitivity.role.isin(required)].delta.min()))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    if decision['adapted']['passes']:
        export_candidate()


def export_candidate():
    origin = OUT/'63_salamander_pattern/autonomous.csv'
    conditioning = OUT/'84_lynx_full_panel/rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
    assert hashlib.sha256(origin.read_bytes()).hexdigest()=='b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
    assert hashlib.sha256(conditioning.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
    pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
    assert pd.read_csv(conditioning).set_index('image_id').loc[pred.index,'cluster'].equals(pred.before)
    assert json.loads((DEST/'decision.json').read_text())['adapted']['passes']
    labels = 'cluster_LynxID2025_miew_mask_'+pred.adapted.astype(str)
    export(origin,{'LynxID2025':labels},DEST,filename='rysi_preskupeni_podle_maskovaneho_tela_miew_lora.csv')



if __name__=='__main__':
    main()
