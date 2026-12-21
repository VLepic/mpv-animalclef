"""Calibrate reciprocal merges on real lynx groups and measure incremental test edits."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.graphs import META
from experiments.lynx_registered_fur import DEST, FKEYS, PANEL, parents
from experiments.pattern_clusters import audit

BASE_FEATURES = ['miew','lora']
FEATURES = {'body':BASE_FEATURES,'geometry':BASE_FEATURES+FKEYS[:4],'heldout':BASE_FEATURES+FKEYS}
PAIR_OUT = ['a','b','score','one','two','size','correct','helped','folds','min_corr','min_excess']


def shortlist(frame,model,method,base,truth=True):
    data = frame.copy()
    data['score'] = model.predict_proba(data[FEATURES[method]])[:,1]
    if method=='heldout':
        data = data[data.folds.eq(2)]
    if method=='geometry':
        data = data[data.inliers.ge(np.log1p(4)-1.e-6)]
    data['one'] = base.loc[data.a].to_numpy(dtype=str)
    data['two'] = base.loc[data.b].to_numpy(dtype=str)
    data = data[data.one.ne(data.two)].copy()
    members = base.groupby(base).groups
    legal = {g for g,idx in members.items()
             if len(idx)<=5 and META.orientation.loc[idx].nunique()==1
             and META.orientation.at[idx[0]] in ('left','right')}
    data = data[data.one.isin(legal)&data.two.isin(legal)].copy()
    if data.empty:
        return pd.DataFrame(columns=PAIR_OUT)
    sizes = base.value_counts()
    data['size'] = data.one.map(sizes)*data.two.map(sizes)
    data = data[data['size'].le(12)].copy()
    canonical = np.sort(data[['one','two']].to_numpy(dtype=str),axis=1)
    data['one'],data['two'] = canonical.T
    sides = data.sort_values('score',ascending=False).drop_duplicates(['one','two'])
    rates = pd.concat([sides[['one','two','score']],sides[['two','one','score']].rename(columns={'one':'two','two':'one'})])
    high = rates[rates.score.eq(rates.groupby('one').score.transform('max'))]
    winners = high[~high.one.duplicated(keep=False)].set_index('one').two
    links = sides[sides.one.map(winners).eq(sides.two)&sides.two.map(winners).eq(sides.one)].copy()
    tags,correct = [],[]
    for r in links.itertuples():
        if truth:
            y1,y2 = META.identity.loc[members[r.one]].to_numpy(dtype=str),META.identity.loc[members[r.two]].to_numpy(dtype=str)
            hits = y1[:,None]==y2
            correct.append(int(hits.sum()))
            tags.append(tuple(set(y1[hits.any(1)])))
        else:
            correct.append(None)
            tags.append(())
    links['correct'] = correct
    links['helped'] = tags
    return links[PAIR_OUT].sort_values('score',ascending=False)


def calibrate(votes):
    if votes.empty:return None
    ranked = votes.sort_values('score',ascending=False).reset_index(drop=True)
    correct=ranked.correct.cumsum()
    total=ranked['size'].cumsum()
    names=set()
    counts=[]
    for group in ranked.helped:
        names.update(group)
        counts.append(len(names))
    fit = ranked[(correct>=.98*total)&(np.asarray(counts)>=3)&~ranked.score.duplicated(keep='last')]
    if fit.empty:return None
    i=max(fit.index,key=lambda i:(correct.at[i],correct.at[i]/total.at[i],ranked.score.at[i]))
    return dict(threshold=ranked.score.at[i],correct=int(correct.at[i]),added=int(total.at[i]),identities=counts[i])


def main():
    bases=parents()
    pairs={role:pd.read_csv(DEST/f'{role}_pairs.csv.gz') for role in bases}
    train=pairs['train']
    y=META.identity.loc[train.a].to_numpy()==META.identity.loc[train.b].to_numpy()
    models={method:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(train[fields],y)
            for method,fields in FEATURES.items()}
    models_train=set(META.identity.loc[bases['train'].index])|set(META.identity.loc[bases['cal'].index])
    checks,metrics,rules,added,inventory=[],[],{},[],[]
    for method,model in models.items():
        calibration=shortlist(pairs['cal'],model,method,bases['cal'])
        rules[method]=calibrate(calibration)
        inventory.append(calibration.assign(role='cal',base='development',method=method))
    pd.DataFrame([dict(method=method,active=c is not None,**(c or {})) for method,c in rules.items()]).to_csv(DEST/'calibration.csv',index=False)
    for role,base in bases.items():
        if role=='train':continue
        d=pairs[role]
        if role!='test':
            y=META.identity.loc[d.a].to_numpy()==META.identity.loc[d.b].to_numpy()
            if role!='cal':assert models_train.isdisjoint(META.identity.loc[base.index])
            for method,model in models.items():
                usable = d.folds.eq(2) if method=='heldout' else d.inliers.ge(np.log1p(4)-1.e-6) if method=='geometry' else d.a.notna()
                if usable.any():
                    score=model.predict_proba(d.loc[usable,FEATURES[method]])[:,1]
                    measures=dict(ap=average_precision_score(y[usable],score)) if y[usable].any() else dict(ap=None)
                    checks.append(dict(role=role,method=method,candidates=len(d),eligible=int(usable.sum()),positive=int(y[usable].sum()),**measures))
        if role=='cal':continue
        original=pd.read_csv(PANEL/f'{role}_predictions.csv',dtype={'base':str}).set_index('image_id').base
        out=pd.DataFrame(index=base.index)
        for label,parent in [('planned',base),('parent',original)]:
            out[label]=parent
            members=parent.groupby(parent).groups
            for method,model in models.items():
                choices=shortlist(d,model,method,parent,role!='test')
                inventory.append(choices.assign(role=role,base=label,method=method))
                rule=rules[method]
                keep=choices[choices.score.ge(rule['threshold'])] if rule else choices.iloc[:0]
                pred=parent.copy()
                for r in keep.itertuples():
                    pred.loc[members[r.two]]=r.one
                    for a in members[r.one]:
                        for b in members[r.two]:
                            added.append(dict(role=role,base=label,method=method,a=min(a,b),b=max(a,b),
                                              correct=None if role=='test' else META.identity.at[a]==META.identity.at[b]))
                out[label+'_'+method]=pred
                y=None if role=='test' else META.identity.loc[parent.index].to_numpy()
                stats=audit(parent.to_numpy(),pred.to_numpy(),y)
                assert stats['removed']==0 and keep['size'].sum()==stats['added']
                if y is not None:
                    stats['base_ari']=adjusted_rand_score(y,parent)
                    stats['delta']=stats['ari']-stats['base_ari']
                metrics.append(dict(role=role,base=label,method=method,images=len(parent),
                                    proposals=len(choices),accepted=len(keep),**stats))
        out.to_csv(DEST/f'{role}_predictions.csv')
    reports=pd.DataFrame(metrics)
    edits=pd.DataFrame(added,columns=['role','base','method','a','b','correct'])
    reports.to_csv(DEST/'evaluation.csv',index=False)
    edits.to_csv(DEST/'added_pairs.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'pair_quality.csv',index=False)
    pd.concat(inventory,ignore_index=True).to_csv(DEST/'proposals.csv',index=False)
    s=reports[reports.method.eq('heldout') & reports.base.eq('planned')].set_index('role')
    known=s.drop(index='test')
    true=edits[edits.method.eq('heldout') & edits.base.eq('planned') & edits.role.ne('test') & edits.correct.eq(True)]
    if (s.at['test','added']>0 and s.loc[['holdout','mixed'],'delta'].min()>0 and
            known.delta.min()>=0 and (known.correct_added>=.95*known.added).all() and META.identity.loc[true.a].nunique()>=3):
        file=PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(file.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        target=pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(file).set_index('image_id').loc[target.index,'cluster'].equals(target.planned)
        export(file,{'LynxID2025':target.planned_heldout},DEST,filename='rysi_spojeni_podle_zarovnane_kresby_srsti.csv')


if __name__=='__main__':
    main()
