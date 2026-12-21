"""Calibrate average-linkage groups on real dorsal recaptures and test target-neighbour stability."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_connected_recaptures as connected
from experiments import salamander_density_transfer as ribbons
from experiments import salamander_same_partition as prior
from experiments.graphs import META,OUT
from experiments.salamander_connected_training import STRESS,designs
from experiments.salamander_large_dorsal import COLS
from experiments.salamander_mixed_vote import prepare

DEST = OUT/'152_salamander_dorsal_linkage'
Q = (.02,.05,.10)


def pigments():
    dorsal,raw = ribbons.dorsal_features()
    features = {k:raw[k] for k in ('elastic','rigid','density','contrast')}
    with np.load(OUT/'106_salamander_dorsal_landmarks/similarities.npz') as data:
        pos = pd.Index(data['image_id']).get_indexer(dorsal)
        assert pos.min()>=0
        for i in range(4):
            scores = np.maximum(data[f'oriented{i}'],data[f'mirror{i}'])[np.ix_(pos,pos)]
            visible = scores>-1.5
            features['zone'+str(i)] = np.where(visible,scores,0.)
            features['visible'+str(i)] = visible
    return dorsal,features


def pairs(index,ids,features,dorsal,patterns):
    df = prior.feature_table(index,ids,features)[COLS].copy()
    a,b = np.triu_indices(len(index),1)
    loc = dorsal.get_indexer(index)
    assert loc.min()>=0
    for name,m in patterns.items():
        df[name] = m[loc[a],loc[b]]
    return df


def scores(index,model,features,cols):
    a,b = np.triu_indices(len(index),1)
    matrix = np.zeros((len(index),)*2)
    matrix[a,b] = matrix[b,a] = np.clip(model.decision_function(features[cols]),-40,40)
    return matrix


def last_merge(matrix):
    a,b = np.triu_indices(len(matrix),1)
    return 40-linkage(40-matrix[a,b],method='average')[-1,2]


def partition(views,thresholds,q,raw):
    evidence = np.median(np.stack([v-thresholds[k,q] for k,v in views.items()]),axis=0)
    a,b = np.triu_indices(len(raw),1)
    tree = linkage(85-evidence[a,b],method='average')
    before = fcluster(tree,85,criterion='distance')
    graph = (before[:,None]==before)|(raw>=24)
    return connected_components(graph,directed=False)[1]


def evaluation_sets():
    design,control,target = designs()
    chosen = pd.read_csv(STRESS/'selected_groups.csv',dtype={'cluster':str})
    parents,groups,rank = {},{},{}
    for r in chosen.itertuples():
        p = pd.read_csv(connected.DEST/f'{r.panel}_stages.csv',dtype={'density107':str}).set_index('image_id').density107
        q = pd.Index(np.fromstring(r.members,sep=',',dtype=int))
        assert p.loc[q].nunique()==1 and int(p.eq(p.loc[q[0]]).sum())==len(q)
        parents[r.panel] = p
        groups[r.panel] = {str(r.cluster):q}
    origin = pd.read_csv(OUT/'148_salamander_joint_ari/test_density107.csv').set_index('image_id').after
    giant = origin.index[origin.eq(origin.value_counts().idxmax())]
    assert len(giant)==52
    parents['test'] = origin
    groups['test'] = {'giant':giant}
    for panel in ('new0_neighbours','new1_neighbours','holdout_neighbours'):
        series = pd.read_csv(OUT/f'147_salamander_mixed_panels/{panel}_predictions.csv').set_index('image_id').majority
        tag = series.loc[giant].value_counts().idxmax()
        parents[panel] = series
        groups[panel] = {'giant':series.index[series.eq(tag)]}
    for k,p in parents.items():
        rank[k] = p.index[META.orientation.loc[p.index].eq('top')]
    dev = design['fold0']['cal'].union(design['fold0']['fit'])
    unique = META[META.dataset.eq('SalamanderID2025') & META.split.eq('train')]
    family = unique.index[unique.identity.isin(META.identity.loc[target])]
    assert set(unique.identity.loc[family]).isdisjoint(unique.identity.loc[control])
    for pop,s in [('control',control),('family',family)]:
        top = s[META.orientation.loc[s].eq('top')]
        for domain,others in [('development',dev),('competition',origin.index)]:
            k = pop+'_'+domain
            rank[k] = connected.context(top,others,15120)
            groups[k] = {name:v for name,v in META.loc[top].groupby('identity').groups.items() if len(v)>=2}
    return design,chosen,rank,groups,parents,giant


def models(design,rank,*,save_calibration=True):
    ids,features = prepare()
    dorsal,patterns = pigments()
    cuts = {}
    cal_log = []
    predictions = {variant:{k:{} for k in rank} for variant in ('body','pigment')}
    with np.load(connected.DEST/'adapted.npz') as archive:
        pos = pd.Index(archive['ids']).get_indexer(ids)
        assert pos.min()>=0
        for count,(fold,s) in enumerate(design.items()):
            v = archive[fold][pos]
            features['adapted'] = v@v.T
            fit = s['fit'][META.orientation.loc[s['fit']].eq('top')]
            train = pairs(fit,ids,features,dorsal,patterns)
            a,b = np.triu_indices(len(fit),1)
            y = META.identity.loc[fit].to_numpy()
            cal = s['cal'][META.orientation.loc[s['cal']].eq('top')]
            context = connected.context(cal,fit,15110+count)
            targets = {'cal':context,**rank}
            inputs = {k:pairs(ix,ids,features,dorsal,patterns) for k,ix in targets.items()}
            for variant,cols in [('body',COLS),('pigment',list(train.columns))]:
                model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(train[cols],y[a]==y[b])
                values = {k:scores(ix,model,inputs[k],cols) for k,ix in targets.items()}
                floors = []
                for identity,g in META.loc[cal].groupby('identity').groups.items():
                    if len(g)>=2:
                        loc = context.get_indexer(g)
                        level = last_merge(values['cal'][np.ix_(loc,loc)])
                        floors.append(level)
                        cal_log.append(dict(variant=variant,fold=fold,identity=identity,photos=len(g),last=level))
                for q in Q:
                    cuts[variant,fold,q] = np.quantile(floors,q,method='lower')
                for k in rank:
                    predictions[variant][k][fold] = values[k]
    if save_calibration:
        pd.DataFrame(cal_log).to_csv(DEST/'calibration.csv',index=False)
        pd.DataFrame([dict(variant=v,fold=f,q=q,cut=t) for (v,f,q),t in cuts.items()]).to_csv(DEST/'thresholds.csv',index=False)
    return predictions,cuts


def main():
    design,chosen,rank,groups,parents,giant = evaluation_sets()
    p,thresholds = models(design,rank)
    rd,raw,_ = prior.load()
    records,edge_log,stable = [],[],[]
    for variant,panels in p.items():
        cut = {(fold,q):thresholds[variant,fold,q] for fold in design for q in Q}
        for q in Q:
            test_edges = None
            for name,index in rank.items():
                output = parents[name].copy() if name in parents else None
                for tag,group in groups[name].items():
                    loc,pos = index.get_indexer(group),rd.index.get_indexer(group)
                    s = {f:v[np.ix_(loc,loc)] for f,v in panels[name].items()}
                    labels = partition(s,cut,q,raw[np.ix_(pos,pos)])
                    known = META.identity.loc[group].notna()
                    record,edges = connected.measure(group,labels,bool(known.all()),name,tag,q)
                    records.append(dict(variant=variant,**record))
                    edge_log.append(edges.assign(variant=variant))
                    if output is not None and record['removed']:
                        largest = np.bincount(labels).argmax()
                        output.loc[group] = [output.at[group[0]] if c==largest else f'{output.at[group[0]]}_pigment152_{c}' for c in labels]
                    if name=='test':
                        test_edges = {(min(a,b),max(a,b)) for a,b in edges.loc[edges.removed,['a','b']].itertuples(index=False,name=None)}
                    if name.endswith('_neighbours'):
                        shared = set(giant.intersection(group))
                        ref = {pair for pair in test_edges if set(pair)<=shared}
                        pred = {(min(a,b),max(a,b)) for a,b in edges.loc[edges.removed,['a','b']].itertuples(index=False,name=None)
                                if a in shared and b in shared}
                        stable.append(dict(variant=variant,q=q,panel=name,shared_photos=len(shared),before=len(ref),
                                           after=len(pred),jaccard=len(ref&pred)/len(ref|pred) if ref|pred else 1.))
                if output is not None and variant=='pigment' and q==.05:
                    pd.DataFrame(dict(before=parents[name],after=output)).to_csv(DEST/f'{name}_predictions.csv')
    result = pd.DataFrame(records)
    result.to_csv(DEST/'groups.csv',index=False)
    edges = pd.concat(edge_log,ignore_index=True)
    edges['a'],edges['b'] = np.minimum(edges.a,edges.b),np.maximum(edges.a,edges.b)
    edges.to_csv(DEST/'pairs.csv.gz',index=False)
    stability = pd.DataFrame(stable)
    stability.to_csv(DEST/'stability.csv',index=False)
    summaries = []
    for (variant,q),df in edges.groupby(['variant','q']):
        field = result[(result.variant==variant)&(result.q==q)]
        rare = df[df.panel.isin(chosen.panel)].groupby(['a','b']).agg(same=('same','first'),removed=('removed','any'))
        true = rare.same.astype(bool)
        ncut,ncorrect,ntrue,nlost = map(int,(rare.removed.sum(),(rare.removed&~true).sum(),true.sum(),(rare.removed&true).sum()))
        passed = ncut>0 and ncorrect/ncut>=.95 and nlost<=.10*ntrue
        affected = set(field.loc[field.correct_removed.gt(0),'panel'])
        passed &= set(chosen[chosen['mode']!='uniform'].panel).issubset(affected)
        info = dict(variant=variant,q=q,removed=ncut,correct=ncorrect,true_pairs=ntrue,lost=nlost)
        for pop in ('control','family'):
            for dom in ('development','competition'):
                g = field[field.panel.eq(pop+'_'+dom)]
                retention = 1-g.lost.sum()/g.true_pairs.sum()
                complete = g.after_clusters.eq(1).mean()
                pre = pop+'_'+dom
                info[pre+'_retention'] = retention
                info[pre+'_complete'] = complete
                passed &= retention>=.95 and (pop!='control' or complete>=.90)
        j = stability[(stability.variant==variant)&(stability.q==q)].jaccard.min()
        test = field[field.panel.eq('test')].iloc[0]
        summaries.append(dict(**info,min_jaccard=j,test_removed=test.removed,pass_conditions=bool(passed and j>=.90 and test.removed>0)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(DEST/'summary.csv',index=False)
    main_row = summary[summary.variant.eq('pigment') & summary.q.eq(.05)].iloc[0]
    (DEST/'decision.json').write_text(json.dumps(dict(primary_pass=bool(main_row.pass_conditions),test_removed=int(main_row.test_removed)),indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
