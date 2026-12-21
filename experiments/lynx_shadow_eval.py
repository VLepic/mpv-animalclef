"""Transfer the frozen gallery rules to the new competition-sized lynx panel."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import graphs
from experiments.lynx_flank_gallery import Banks, best, labelled_merge, measure
from experiments.lynx_flank_tokens import DEST as EXP

DEST=graphs.OUT/'84_lynx_full_panel'


def main():
    banks=Banks()
    m=banks.meta
    models=joblib.load(EXP/'calibrated_models.joblib')
    panels={p:pd.read_csv(DEST/f'{p}_parent.csv',dtype={'final':str}).set_index('image_id').final
            for p in ('mixed','unseen','familiar')}
    parents={**panels}
    for role in ('holdout','extra','test'):
        parents[role]=pd.read_csv(EXP/f'{role}_predictions.csv',dtype={'base':str}).set_index('image_id').base
    train=m.index[m.split.eq('train')]
    reserved=parents['holdout'].index.union(parents['extra'].index)
    stats,groups,sensitivity,checks=[],[],[],[]
    for role,base in parents.items():
        truth=m.loc[base.index].identity
        refs=train if role=='test' else train.difference(panels['mixed'].index if role in panels else reserved)
        out=pd.DataFrame({'base':base})
        for scenario in ('known','anonymous'):
            if scenario=='known':
                features=banks.features(base.index,refs,m.identity)
            else:
                one=base.map(base.value_counts()).eq(1)
                features=banks.features(base.index[one],base.index[~one],base)
            features['episode']=0
            accepted={}
            for name,(model,cut) in models.items():
                v=best(features,model,name)
                v['accepted']=v.support&v.score.ge(cut)
                accepted[name]=v
            both=accepted['multi'].set_index('query').copy()
            local=accepted['fur'].set_index('query')
            both['accepted']=both.accepted & local.accepted & both.candidate.eq(local.candidate)
            accepted['agreement']=both.reset_index()
            for name,v in accepted.items():
                if scenario=='known':
                    pred=labelled_merge(base,v)
                else:
                    pred=base.copy()
                    move=v[v.accepted].set_index('query').candidate
                    pred.loc[move.index]=move
                col=f'{scenario}_{name}'
                out[col]=pred
                measure(m,base,pred,role,scenario,name,stats,groups)
                if role not in panels and name!='agreement':
                    old=pd.read_csv(EXP/f'{role}_predictions.csv',dtype={col:str}).set_index('image_id')
                    assert old.loc[base.index,col].equals(pred.rename(col))
                    checks.append(dict(role=role,method=col,rows=len(base)))
                if role!='test':
                    original=adjusted_rand_score(truth,base)
                    for target,idx in pred.groupby(pred).groups.items():
                        if base.loc[idx].nunique()>1:
                            reverted=pred.copy()
                            reverted.loc[idx]=base.loc[idx]
                            sensitivity.append(dict(role=role,scenario=scenario,method=name,restored=target,
                                                    remaining_delta=adjusted_rand_score(truth,reverted)-original))
        out.to_csv(DEST/f'{role}_predictions.csv')
    pd.DataFrame(stats).to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(groups).to_csv(DEST/'merges.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/'sensitivity.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'transfer_checks.csv',index=False)


if __name__=='__main__':
    main()
