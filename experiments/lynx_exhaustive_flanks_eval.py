"""Calibrate direct texture evidence separately from its propagation over a cluster."""
import hashlib
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_registered_fur as fur
from experiments.competition_graph import export
from experiments.graphs import META
from experiments.lynx_exhaustive_flanks import DEST, eligible, frames
from experiments.pattern_clusters import audit


def direct(frame,corr,margin):
    return frame[frame.folds.eq(2)&frame.min_corr.ge(corr)&frame.min_excess.ge(margin)]


def support(frame,base,inliers):
    strong=frame[frame.inliers.ge(np.log1p(inliers)-1.e-6)&frame.spread.ge(.04)]
    pairs={(r.a,r.b) for r in strong.itertuples()}
    active={}
    for groups in eligible(base).values():
        for group,keys in groups.items():
            n=len(keys)
            graph=np.eye(n,dtype=bool)
            for i,a in enumerate(keys):
                for j in range(i):
                    b=keys[j]
                    graph[i,j]=graph[j,i]=(min(a,b),max(a,b)) in pairs
            if connected_components(graph,directed=False,return_labels=False)==1:
                active[group]=keys
    return active


def merges(frame,base,active,corr,margin):
    edges=direct(frame,corr,margin)
    options={}
    for r in edges.itertuples():
        one,two=base.at[r.a],base.at[r.b]
        a,b=r.a,r.b
        if one==two or one not in active or two not in active:
            continue
        if one>two:
            one,two,a,b=two,one,b,a
        if len(active[one])*len(active[two])>12:
            continue
        options.setdefault((one,two),[]).append((a,b,r.min_excess,r.min_corr,r.in_shortlist))
    scores={}
    for (one,two),links in options.items():
        left,right,excess,corrs,_=zip(*links,strict=True)
        if min(len(set(left)),len(set(right)))<min(2,len(active[one]),len(active[two])):
            continue
        scores[one,two]=(len(links),*max(zip(excess,corrs,strict=True)))
    neighbours={}
    for (one,two),score in scores.items():
        for a,b in [(one,two),(two,one)]:
            neighbours.setdefault(a,[]).append((b,score))
    fav={}
    for g,candidates in neighbours.items():
        high=max(score for _,score in candidates)
        tied=[name for name,score in candidates if score==high]
        fav[g]=tied[0] if len(tied)==1 else None
    return {pair:options[pair] for pair in scores if fav[pair[0]]==pair[1] and fav[pair[1]]==pair[0]}


def apply(base,accepted,role):
    groups=base.groupby(base).groups
    pred=base.copy()
    changes=[]
    for (one,two),edges in accepted.items():
        pred.loc[groups[two]]=one
        for a,b in product(groups[one],groups[two]):
            y=None if role=='test' else META.identity.at[a]==META.identity.at[b]
            changes.append(dict(role=role,one=one,two=two,a=min(a,b),b=max(a,b),correct=y,
                                evidence=len(edges),new_evidence=sum(not k[-1] for k in edges)))
    return pred,changes


def calibrate(base):
    frame=pd.read_csv(DEST/'cal_development_pairs.csv.gz')
    earlier=pd.read_csv(fur.DEST/'cal_pairs.csv.gz')
    earlier['first']=np.minimum(earlier.a,earlier.b)
    earlier['b']=np.maximum(earlier.a,earlier.b)
    earlier['a']=earlier['first']
    pool=pd.concat([frame,earlier],ignore_index=True).drop_duplicates(['a','b'])
    records=[]
    for inliers in (4,8):
        active=support(frame,base,inliers)
        for corr,margin in product((0.,.2,.4),(0.,.025,.05)):
            links=direct(pool,corr,margin)
            y1=META.identity.loc[links.a].to_numpy(dtype=str)
            y2=META.identity.loc[links.b].to_numpy(dtype=str)
            true=y1==y2
            good=merges(frame,base,active,corr,margin)
            _,edits=apply(base,good,'cal')
            right=[e for e in edits if e['correct']]
            animals={META.identity.at[e['a']] for e in right}
            keep=(len(links)>0 and true.sum()>=10 and true.mean()>=.99 and len(set(y1[true]))>=3
                  and len(animals)>=2 and len(right)==len(edits))
            records.append(dict(inliers=inliers,corr=corr,margin=margin,photo_pairs=len(links),photo_correct=int(true.sum()),
                                photo_animals=len(set(y1[true])),groups=len(good),added=len(edits),correct=len(right),
                                improved_animals=len(animals),qualifies=keep))
    options=pd.DataFrame(records)
    options.to_csv(DEST/'calibration.csv',index=False)
    valid=options[options.qualifies].sort_values(['correct','inliers','corr','margin'],ascending=False)
    return valid.iloc[0] if len(valid) else None


def main():
    src=fur.parents()
    rule=calibrate(src['cal'])
    metrics,changes,coverage=[],[],[]
    for role,label,base in frames():
        frame=pd.read_csv(DEST/f'{role}_{label}_pairs.csv.gz')
        evidence=frame[frame.folds.eq(2)]
        known=role!='test'
        correct=META.identity.loc[evidence.a].to_numpy()==META.identity.loc[evidence.b].to_numpy() if known else None
        new=evidence[~evidence.in_shortlist]
        coverage.append(dict(role=role,base=label,total=len(frame),new=int((~frame.in_shortlist).sum()),
                             registered=len(evidence),registered_correct=None if not known else int(correct.sum()),
                             newly_registered=len(new),new_correct=None if not known else int(correct[~evidence.in_shortlist].sum())))
        if rule is not None:
            available=support(frame,base,int(rule.inliers))
            groups=merges(frame,base,available,rule['corr'],rule.margin)
        else:
            groups={}
        pred,edits=apply(base,groups,role)
        changes.extend(dict(base=label,**e) for e in edits)
        y=META.identity.loc[base.index].to_numpy() if known else None
        stats=audit(base.to_numpy(),pred.to_numpy(),y)
        assert stats['added']==len(edits) and stats['removed']==0
        if known:
            stats['base_ari']=adjusted_rand_score(y,base)
            stats['delta']=stats['ari']-stats['base_ari']
        metrics.append(dict(role=role,base=label,images=len(base),merges=len(groups),**stats))
        pd.DataFrame({'before':base,'after':pred}).to_csv(DEST/f'{role}_{label}_predictions.csv')
    scores=pd.DataFrame(metrics)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    edges=pd.DataFrame(changes,columns=['role','base','one','two','a','b','correct','evidence','new_evidence'])
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    pd.DataFrame(coverage).to_csv(DEST/'coverage.csv',index=False)
    results=scores[scores.base.eq('planned')].set_index('role')
    known=results.drop(index='test')
    true=edges[edges.base.eq('planned')&edges.role.ne('test')&edges.correct.eq(True)]
    if (rule is not None and results.at['test','added']>0 and results.loc[['holdout','mixed'],'delta'].min()>0 and
            known.delta.min()>=0 and (known.correct_added>=.95*known.added).all() and META.identity.loc[true.a].nunique()>=3):
        file=fur.PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(file.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        target=pd.read_csv(DEST/'test_planned_predictions.csv').set_index('image_id')
        assert pd.read_csv(file).set_index('image_id').loc[target.index,'cluster'].equals(target.before)
        export(file,{'LynxID2025':target.after},DEST,filename='rysi_spojeni_podle_dvou_casti_srsti.csv')


if __name__=='__main__':
    main()
