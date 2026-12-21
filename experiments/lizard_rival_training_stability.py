"""Sensitivity of the borderline geometric margin to the identities in the fit."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lizard_geometric_rivals as rivals
from experiments.lizard_rival_transfer import frozen


def panels():
    setup=rivals.models()
    out={}
    for role in ['cal','holdout',*rivals.NEW,'test']:
        links,archive,_,truth=rivals.evidence(role,setup)
        _,options=rivals.proposals(links,archive.before,truth,'texture132')
        flags=links[links.t_score.notna()][['a','b','one','two']]
        data=rivals.geometry_data(role).copy()
        out[role]=(data[['a','b']].copy(),rivals.matrix(data,False),archive.before,options,flags,truth)
    return out


def run():
    params=frozen()
    fit=rivals.geometry_data('fit')
    truth=rivals.load_role('fit').identity
    left,right=truth.loc[fit.a].to_numpy(),truth.loc[fit.b].to_numpy()
    animals=np.unique(truth)
    assert len(animals)==96
    x=rivals.matrix(fit,False)
    frames=panels()
    report,all_edges=[],[]
    random=np.random.default_rng(175)
    for rep in range(5):
        for fold,omit in enumerate(np.array_split(random.permutation(animals),4)):
            keep=~np.isin(left,omit)&~np.isin(right,omit)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x[keep],left[keep]==right[keep])
            for role,(raw,features,base,opts,flags,identity) in frames.items():
                scores=rivals.rivals(raw.assign(logit=model.decision_function(features)),base)
                members=flags.merge(scores[['a','b','margin']],on=['a','b'],validate='one_to_one')
                margins=members.groupby(['one','two']).margin.min()
                proposals=opts.drop(columns='margin').join(margins,on=['one','two'],validate='one_to_one')
                if role=='cal':
                    rivals.choose_threshold(proposals,'texture132','margin_only',params)
                    cut=params['cuts']['texture132']['margin_only']
                for version,bound in [('fixed',3.),('refit_cal',cut)]:
                    joined=proposals[proposals.new92&proposals.spatial]
                    accepted=joined[joined.margin.gt(bound)] if bound is not None else joined.iloc[:0]
                    take=members.merge(accepted[['one','two']],on=['one','two'],validate='many_to_one')
                    n=len(take)
                    correct=None
                    if identity is not None:
                        correct=int((identity.loc[take.a].to_numpy()==identity.loc[take.b].to_numpy()).sum())
                    report.append(dict(rep=rep,fold=fold,role=role,threshold_policy=version,threshold=bound,
                                       training_pairs=int(keep.sum()),groups=len(accepted),pairs=n,correct=correct))
                    if role=='test':
                        original=members[(members.a=='15358')&(members.b=='15459')]
                        assert len(original)==1
                        all_edges.append(dict(rep=rep,fold=fold,threshold_policy=version,threshold=bound,
                                          margin=original.margin.iloc[0],retained=bool(((take.a=='15358')&(take.b=='15459')).any())))
    pd.DataFrame(report).to_csv(rivals.DEST/'training_stability.csv',index=False)
    pd.DataFrame(all_edges).to_csv(rivals.DEST/'borderline_pair.csv',index=False)


if __name__=='__main__':
    run()
