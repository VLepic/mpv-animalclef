"""Measure retrieval and reciprocal merges from like-sided regional embeddings."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_conflicting_gallery import panels
from experiments.lynx_regional_embeddings import DEST, ORIGINAL
from experiments.lynx_registered_fur import parents
from experiments.pattern_clusters import audit
from experiments.turtle_scute_eval import cutoff

GLOBAL = ['miew','full']
REGIONAL = GLOBAL + ['body','parts','residual','second_residual']


def bank(path):
    with np.load(path) as arrays:
        return {k:v for k,v in arrays.items()}


def cosine(x):
    v = torch.nn.functional.normalize(torch.as_tensor(x,device='cuda').float())
    return (v @ v.T).cpu().numpy()


def features(base,ids,models,miew):
    pos = ids.get_indexer(base.index)
    assert (pos>=0).all()
    side = META.orientation.loc[base.index].fillna('').to_numpy()
    a,b = np.triu_indices(len(pos),1)
    same = (side[a]==side[b]) & np.isin(side[a],['left','right'])
    a,b = a[same],b[same]
    mass = models['frozen']['mass'][pos].astype('f')
    common = np.minimum(mass[a],mass[b])
    common[common<2] = 0
    enough = (common>0).sum(axis=1)>=3
    a,b,common = a[enough],b[enough],common[enough]
    w = common / common.sum(axis=1,keepdims=True)
    data = pd.DataFrame({'a':base.index.to_numpy()[a],'b':base.index.to_numpy()[b],
                         'miew':cosine(miew[pos])[a,b]})
    for name,m in models.items():
        assert np.array_equal(mass,m['mass'][pos])
        for col in ('full','body'):
            data[name+'_'+col] = cosine(m[col][pos])[a,b]
        for col,key in [('parts','region'),('residual','residual')]:
            values = np.column_stack([cosine(m[key][pos,i])[a,b] for i in range(6)])
            data[name+'_'+col] = (values*w).sum(axis=1)
            if col=='residual':
                values[w==0] = -np.inf
                data[name+'_second_residual'] = np.partition(values,-2,axis=1)[:,-2]
    return data


def proposals(d,base,labeled):
    edges = d[['a','b','score']].copy()
    a,b = (base.loc[edges[k]].to_numpy(dtype=str) for k in ('a','b'))
    flip = a>b
    edges['one'],edges['two'] = np.where(flip,b,a),np.where(flip,a,b)
    edges['left'],edges['right'] = np.where(flip,edges.b,edges.a),np.where(flip,edges.a,edges.b)
    sizes = base.value_counts()
    edges['left_size'],edges['right_size'] = edges.one.map(sizes),edges.two.map(sizes)
    edges['size'] = edges.left_size*edges.right_size
    edges = edges[edges.one.ne(edges.two)&edges['size'].le(24)].sort_values('score',ascending=False)
    keys = ['one','two']
    prior = edges.groupby(keys,sort=False).cumcount()
    shared = sum(edges.groupby(keys+[col],sort=False).cumcount() for col in ('left','right'))
    keep = (prior>shared) | (edges[['left_size','right_size']].min(axis=1)==1)
    choices = edges.loc[keep].drop_duplicates(keys).copy()
    bids = pd.concat([choices[keys+['score']],choices[keys+['score']].rename(columns={'one':'two','two':'one'})])
    high = bids[bids.score.eq(bids.groupby('one').score.transform('max'))]
    top = high[~high.one.duplicated(keep=False)].set_index('one').two
    choices = choices[choices.one.map(top).eq(choices.two)&choices.two.map(top).eq(choices.one)].copy()
    groups = base.groupby(base).groups
    if labeled:
        truth = META.identity
        hits = [set(truth.loc[groups[r.one]]) & set(truth.loc[groups[r.two]]) for r in choices.itertuples()]
        choices['animals'] = [tuple(sorted(h)) for h in hits]
        choices['correct'] = [int((truth.loc[groups[r.one]].to_numpy()[:,None]==truth.loc[groups[r.two]].to_numpy()).sum())
                              for r in choices.itertuples()]
    return choices


def retrieval(d,role,scores,known):
    truth = META.identity
    forward = d[['a','b']].copy()
    forward['true'] = truth.loc[d.a].to_numpy()==truth.loc[d.b].to_numpy()
    forward['new_a'],forward['new_b'] = ~truth.loc[d.a].isin(known).to_numpy(),~truth.loc[d.b].isin(known).to_numpy()
    for k,s in scores.items():
        forward[k] = s
    directed = pd.concat([forward,forward.rename(columns={'a':'b','b':'a','new_a':'new_b','new_b':'new_a'})],ignore_index=True)
    quality,queries = [],[]
    for cohort,df in [('all',directed),('unseen_queries',directed[directed.new_a]),('unseen_only',directed[directed.new_a&directed.new_b])]:
        if not df.true.any():
            continue
        positive = df.groupby('a').true.any()
        for name in scores:
            best = df.loc[df.groupby('a')[name].idxmax(),['a','b','true']]
            best = best[best.a.map(positive)]
            quality.append(dict(role=role,cohort=cohort,method=name,queries=len(best),
                         hits=int(best.true.sum()),directed_pairs=len(df),positive=int(df.true.sum()),
                         ap=average_precision_score(df.true,df[name])))
            queries.append(best.assign(role=role,cohort=cohort,method=name))
    return quality,queries


def evaluate(models,ids,miew,dest,primary_name,known,basefile,matched_control=None):
    cases = parents() | panels()
    dev = [set(META.identity.loc[cases[k].index]) for k in ('train','cal')]
    assert dev[0].isdisjoint(dev[1])
    for role,base in cases.items():
        if role not in ('train','cal','test'):
            assert (dev[0]|dev[1]).isdisjoint(META.identity.loc[base.index])
    assert set(META.identity.loc[cases['panel_a'].index]).isdisjoint(META.identity.loc[cases['panel_b'].index])
    columns = {n+'_'+mode:[c if c=='miew' else n+'_'+c for c in cols]
               for n in models for mode,cols in [('global',GLOBAL),('regional',REGIONAL)]}
    fit = features(cases['train'],ids,models,miew)
    y = META.identity.loc[fit.a].to_numpy()==META.identity.loc[fit.b].to_numpy()
    classifiers = {k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(fit[v],y) for k,v in columns.items()}
    coefs = [dict(method=k,feature=c,standardized_coefficient=float(v)) for k,model in classifiers.items()
             for c,v in zip(columns[k],model[-1].coef_[0],strict=True)]
    pd.DataFrame(coefs).to_csv(dest/'coefficients.csv',index=False)
    quality,queries,stats,moves,choices,thresholds = [],[],[],[],[],{}
    for role,base in cases.items():
        print(role,len(base),flush=True)
        d = fit if role=='train' else features(base,ids,models,miew)
        probabilities = {k:model.predict_proba(d[columns[k]])[:,1] for k,model in classifiers.items()}
        if role!='test':
            raw = {n+'_'+c:d[n+'_'+c] for n in models for c in ('full','parts','residual')}
            q,rows = retrieval(d,role,{'miew':d.miew,**raw,**probabilities},known)
            quality.extend(q)
            queries.extend(rows)
        if role=='train':
            continue
        pred = base.to_frame('before')
        groups = base.groupby(base).groups
        truth = None if role=='test' else META.identity.loc[base.index]
        for k,scores in probabilities.items():
            opts = proposals(d.assign(score=scores),base,truth is not None)
            if role=='cal':
                thresholds[k] = cutoff(opts)
            chosen = opts.iloc[:0] if thresholds[k] is None else opts[opts.score.ge(thresholds[k])]
            choices.append(opts.assign(role=role,method=k,accepted=opts.index.isin(chosen.index)))
            p = base.copy()
            for row in chosen.itertuples():
                p.loc[groups[row.two]] = row.one
                moves.extend(dict(role=role,method=k,a=min(a,b),b=max(a,b),correct=None if truth is None else truth.at[a]==truth.at[b])
                             for a in groups[row.one] for b in groups[row.two])
            pred[k] = p
            result = audit(base.to_numpy(),p.to_numpy(),None if truth is None else truth.to_numpy())
            assert result['added']==chosen['size'].sum() and result['removed']==0
            if truth is not None:
                result['delta'] = result['ari']-adjusted_rand_score(truth,base)
                assert result['correct_added']==chosen.correct.sum()
            stats.append(dict(role=role,method=k,proposals=len(opts),merges=len(chosen),**result))
        pred.to_csv(dest/f'{role}_predictions.csv')
    stats,opts = pd.DataFrame(stats),pd.concat(choices,ignore_index=True)
    edges = pd.DataFrame(moves,columns=['role','method','a','b','correct'])
    pd.DataFrame(quality).to_csv(dest/'retrieval.csv',index=False)
    pd.concat(queries,ignore_index=True).to_csv(dest/'first_neighbors.csv.gz',index=False)
    stats.to_csv(dest/'evaluation.csv',index=False)
    opts.to_csv(dest/'reciprocal.csv.gz',index=False)
    edges.to_csv(dest/'added_pairs.csv',index=False)
    (dest/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    k = primary_name+'_regional'
    results = stats[stats.method.eq(k)&~stats.role.isin(['cal','test'])].set_index('role')
    ab = results.loc[['panel_a','panel_b']]
    local = ~edges.role.isin(['cal','test']) & edges.correct.eq(True)
    def pairs(method,mask):
        return set(edges.loc[mask & edges.method.eq(method),['a','b']].itertuples(index=False,name=None))
    added = pairs(k,local)
    different = added-pairs(primary_name+'_global',local)
    test = edges.role.eq('test')
    test_added = pairs(k,test)-pairs(primary_name+'_global',test)
    winners = opts[opts.method.eq(k)&opts.accepted]
    support = winners[~winners.role.isin(['cal','test']) & winners.correct.eq(winners['size'])]
    largest = winners[winners.role.eq('test')]['size'].max()
    animals = len({META.at[a,'identity'] for a,b in added})
    approved = bool(ab.delta.gt(0).all() and (ab.correct_added>=.95*ab.added).all() and results.delta.min()>=0 and animals>=3 and different and test_added and largest<=support['size'].max())
    decision = dict(exported=approved,animals=animals,more_correct_than_global=len(different),
                    novel_correct_vs_frozen_regional=len(added-pairs('frozen_regional',local)),
                    additional_test_vs_global=len(test_added))
    if matched_control is not None:
        new_correct = added-pairs(matched_control,local)
        new_test = pairs(k,test)-pairs(matched_control,test)
        approved = bool(approved and new_correct and new_test)
        decision.update(exported=approved,novel_correct_vs_matched=len(new_correct),novel_test_vs_matched=len(new_test))
    if approved:
        pred = pd.read_csv(dest/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(basefile).set_index('image_id').loc[pred.index,'cluster'].equals(pred.before)
        export(basefile,{'LynxID2025':pred[k]},dest,filename='rysi_slouceni_podle_casti_stejneho_boku.csv')
    (dest/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')


def main():
    models = {n:bank(DEST/f'{n}.npz') for n in ('frozen','adapted')}
    ids = pd.Index(models['frozen']['ids'])
    assert np.array_equal(ids,models['adapted']['ids'])
    m = bank(OUT/'62_reference_gallery/lynx/miew.npz')
    ix = pd.Index(m['image_id']).get_indexer(ids)
    assert (ix>=0).all()
    split = pd.read_csv(ORIGINAL/'split.csv').set_index('image_id')
    known = set(META.identity.loc[split.index[split.used_for_fit|split.used_for_selection]])
    basefile = OUT/'84_lynx_full_panel/rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
    assert hashlib.sha256(basefile.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
    evaluate(models,ids,m['vectors'][ix],DEST,'adapted',known,basefile)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
