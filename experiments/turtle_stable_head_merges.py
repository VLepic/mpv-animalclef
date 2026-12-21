"""Audit each proposed turtle merge under repeated whole-group removal."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import turtle_cross_side_evaluation as head
from experiments import turtle_transfer_evaluation as transfer
from experiments.graphs import META, OUT
from experiments.turtle_cross_side_transfer import DEST as FRESH, FULL, MIX, PRIOR
from experiments.turtle_same_day_body import panels
from experiments.turtle_same_day_consensus import models
from experiments.turtle_scute_eval import BIG

DEST=OUT/'172_turtle_stable_head_merges'
CUTS={'fixed':0.,'stable':.9,'unanimous':1.}


class Scores:
    def __init__(self,parent,bank,model):
        ids,vectors,pose=bank
        self.keys=parent.index[parent.index.isin(ids)]
        pos=ids.get_indexer(self.keys)
        self.model=model
        self.matrices={}
        for name in ['miew','body','historical','cross']:
            v=vectors[name][pos]
            self.matrices[name]=v@v.T
        self.left=pose.left.loc[self.keys].to_numpy()
        self.right=pose.right.loc[self.keys].to_numpy()

    def candidates(self,parent):
        keys=parent.index[parent.index.isin(self.keys)]
        loc=self.keys.get_indexer(keys)
        a,b=np.triu_indices(len(keys),1)
        fields={}
        for name,mat in self.matrices.items():
            local=mat[np.ix_(loc,loc)]
            np.fill_diagonal(local,-np.inf)
            kth=np.partition(local,-5,axis=1)[:,-5]
            fields[name]=local[a,b]
            fields[name+'_margin']=fields[name]-np.maximum(kth[a],kth[b])
        l,r=self.left[loc],self.right[loc]
        fields['opposite']=l[a]*r[b]+r[a]*l[b]
        fields['same_side']=l[a]*l[b]+r[a]*r[b]
        fields['specialist_opposite']=fields['opposite']*(fields['cross']-fields['historical'])
        fields['historical_same']=fields['same_side']*fields['historical']
        logits=self.model.decision_function(pd.DataFrame(fields)[head.FIELDS['directed']])
        return {tuple(sorted((one,two))):score for one,two,score in head.proposals(keys,parent,logits) if score>0}


def evaluate(panel,parent,bank,model,seed):
    calc=Scores(parent,bank,model)
    proposals=calc.candidates(parent)
    votes={p:np.zeros((2,2),dtype=int) for p in proposals}
    labels=parent.unique()
    rng=np.random.default_rng(seed)
    for rep in range(8):
        folds=np.array_split(rng.permutation(labels),5)
        for group in folds:
            remove=set(group)
            eligible=[p for p in proposals if p[0] not in remove and p[1] not in remove]
            if not eligible:
                continue
            hits=calc.candidates(parent[~parent.isin(remove)])
            for p in eligible:
                votes[p][rep//4]+=[int(p in hits),1]
    dates=META.date.loc[parent.index].groupby(parent).agg(['nunique','first'])
    day=dates['first'].where(dates['nunique']==1)
    outcome={}
    trace=[]
    for p,s in proposals.items():
        v=votes[p]
        assert v[:,1].min()>=12
        trace.append(dict(one=p[0],two=p[1],score=s,accepted=v[:,0].sum(),attempts=v[:,1].sum(),
                          part1=v[0,0]/v[0,1],part2=v[1,0]/v[1,1]))
    for label,cut in CUTS.items():
        accepted=[(p[0],p[1],s) for p,s in proposals.items() if votes[p][:,0].sum()>=cut*votes[p][:,1].sum()]
        outcome[label]=accepted
        outcome[label+'_one_day']=[(a,b,s) for a,b,s in accepted if pd.notna(day.at[a]) and day.at[a]==day.at[b]]
    return outcome,trace


def run(part):
    _,_,model=models()
    if part=='archive':
        old=panels()
        source={k:old[k] for k in [*BIG,'test']}
        bank=head.inputs()
    else:
        source={k:pd.read_csv(FRESH/k/'groups.csv',dtype=str).set_index('image_id') for k in [*FULL,*MIX]}
        for f in source.values():
            f.index=f.index.astype(int)
        bank=transfer.banks()
    scores,trace,changes,drops,checks=[],[],[],[],[]
    for i,(name,frame) in enumerate(source.items()):
        for stage in ['before_season','after_season']:
            print(name,stage,flush=True)
            base=frame[stage].astype(str)
            voted,counts=evaluate(name,base,bank,model,i+172+(100 if part=='extra' else 0))
            trace.extend(dict(panel=name,stage=stage,**r) for r in counts)
            truth=META.identity.loc[base.index].dropna()
            output=base.to_frame('before')
            for method,choices in voted.items():
                pred=base.replace({b:a for a,b,s in choices})
                assert pred.nunique()==base.nunique()-len(choices)
                output[method]=pred
                _,pairs=transfer.evidence(name,stage,method,choices,base)
                changes.extend(pairs)
                row=dict(panel=name,stage=stage,method=method,photos=len(base),known_photos=len(truth),
                         groups=len(choices),pairs=len(pairs),known=sum(r['known'] for r in pairs),
                         correct=sum(r['correct'] is True for r in pairs))
                if len(truth):
                    x,y=base.loc[truth.index].to_numpy(),pred.loc[truth.index].to_numpy()
                    t=truth.to_numpy()
                    delta=adjusted_rand_score(t,y)-adjusted_rand_score(t,x)
                    row.update(delta=delta,macro_delta=delta/4)
                    if method in ('stable','stable_one_day'):
                        for animal in np.unique(t):
                            ok=t!=animal
                            diff=adjusted_rand_score(t[ok],y[ok])-adjusted_rand_score(t[ok],x[ok])
                            drops.append(dict(panel=name,stage=stage,method=method,omitted=animal,delta=diff))
                scores.append(row)
                if method=='fixed' and (part=='extra' or stage=='after_season'):
                    if part=='extra':
                        ref=pd.read_csv(FRESH/f'{name}_{stage}_predictions.csv',dtype=str).set_index('image_id').directed
                    else:
                        ref=pd.read_csv(PRIOR/f'{name}_predictions.csv',dtype=str).set_index('image_id').directed_fixed_zero
                    ref.index=ref.index.astype(int)
                    assert adjusted_rand_score(ref.loc[pred.index],pred)==1
                    checks.append(dict(panel=name,stage=stage,paired_agreement=1))
            output.to_csv(DEST/f'{name}_{stage}_predictions.csv')
    pd.DataFrame(scores).to_csv(DEST/f'{part}_evaluation.csv',index=False)
    pd.DataFrame(changes).to_csv(DEST/f'{part}_pairs.csv.gz',index=False)
    pd.DataFrame(trace).to_csv(DEST/f'{part}_votes.csv',index=False)
    pd.DataFrame(drops).to_csv(DEST/f'{part}_leave_one_out.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/f'{part}_reproduction.csv',index=False)


def summary():
    scores=pd.concat([pd.read_csv(DEST/f'{t}_evaluation.csv') for t in ('archive','extra')])
    pairs=pd.concat([pd.read_csv(DEST/f'{t}_pairs.csv.gz') for t in ('archive','extra')])
    analogues,rows=[],[]
    for (stage,method),frame in scores.groupby(['stage','method']):
        d=frame.set_index('panel')
        selected=pairs[(pairs.stage==stage)&(pairs.method==method)]
        target=selected[selected.panel=='test']
        known=selected[selected.panel.isin([*BIG,*FULL])].drop_duplicates(['a','b'])
        orig=known[known.panel.isin(BIG)]
        fresh=known[known.panel.isin(FULL)]
        for (s,l,t),g in target.groupby(['small','large','timing']):
            x=known[(known.small==s)&(known.large==l)&(known.timing==t)]
            analogues.append(dict(stage=stage,method=method,small=s,large=l,timing=t,test_pairs=len(g),
                                  known=len(x),correct=int(x.correct.sum()),animals=x.true_match.nunique()))
        passed=bool(len(target) and len(orig) and orig.correct.mean()>=.95 and len(fresh) and fresh.correct.mean()>=.95
                    and fresh.true_match.nunique()>=3 and d.loc[list(FULL),'delta'].gt(0).all() and d.loc[list(MIX),'delta'].ge(0).all())
        rows.append(dict(stage=stage,method=method,original_known=len(orig),original_correct=int(orig.correct.sum()),
                         new_known=len(fresh),new_correct=int(fresh.correct.sum()),new_animals=fresh.true_match.nunique(),
                         new_min_ari=d.loc[list(FULL),'delta'].min(),mixed_min_ari=d.loc[list(MIX),'delta'].min(),
                         test_pairs=len(target),qualified_for_size_review=passed))
    pd.DataFrame(rows).to_csv(DEST/'summary.csv',index=False)
    pd.DataFrame(analogues).to_csv(DEST/'analogues.csv',index=False)
    print(pd.DataFrame(rows).query("method in ['stable','stable_one_day']").to_string(index=False),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['archive','extra','summary'])
    k=args.parse_args().stage
    summary() if k=='summary' else run(k)
