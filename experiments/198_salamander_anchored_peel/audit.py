"""Measure counterfactual 52-member ARI and summarize natural versus deliberately assembled evidence."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from experiments.graphs import META,OUT
from experiments.visual_recaptures_eval import panels
from source import DEST,Evidence


def sensitivity():
    cases=dict(panels('salamander'))
    test=cases['test']
    previous=pd.read_csv(OUT/'153_salamander_anchored_cut/removed_pairs.csv.gz').query("panel=='test' and pool=='batch' and method=='model'")
    old=set(map(tuple,np.sort(previous[['a','b']].to_numpy(),axis=1)))
    outputs=[]
    evidence=Evidence()
    details=[]
    for stage in ['107','146']:
        parent=test[stage]
        group=sorted(parent.index[parent==parent.at[5445]])
        assert len(group)==52 and 5568 in group and 5890 in group
        index=pd.Index(group)
        x,y=np.triu_indices(52,1)
        p=evidence.ids.get_indexer(group)
        for anchor in (5445,5568):
            i=index.get_loc(anchor); others=np.delete(np.arange(52),i)
            for k in others[np.argsort(-evidence.score[p[i],p[others]],kind='stable')]:
                details.append(dict(stage=stage,anchor=anchor,other=group[k],rank=1+sum(evidence.score[p[i],p[others]]>evidence.score[p[i],p[k]]),
                        image_score=evidence.score[p[i],p[k]],spot_matches=evidence.count[p[i],p[k]],date=META.at[group[k],'date'],
                        strict_frame=group[k] in evidence.neighbors.get(anchor,set())))
        archived_parts=np.isin(group,[5445,5890]).astype(int)
        assert old=={(group[i],group[j]) for i,j in zip(x,y,strict=True) if archived_parts[i]!=archived_parts[j]}
        predicted=pd.read_csv(DEST/f'test_{stage}_partitions.csv').set_index('image_id')
        methods={k:pd.factorize(predicted.loc[group,k])[0] for k in ('calibrated','weaker','both')}
        methods['previous153']=archived_parts
        for surrounding in ('new0','new1'):
            base=cases[surrounding][stage].sample(n=637,random_state=198).sort_index()
            truth=META.identity.loc[base.index].to_numpy()
            prefix=pd.factorize(base)[0]
            before=np.r_[prefix,np.full(52,10000)]
            for repeated in (False,True):
                for major in ('105','233','other'):
                    for count in (1,2,4,8,14,26,27,40,49):
                        focal={'105':5445,'233':5568,'other':None}[major]
                        ygroup=np.array([f'other_{q}' for q in group],dtype=object)
                        for photo,lab in [(5445,'105'),(5568,'233')]+([(5890,'105')] if repeated else []):
                            ygroup[index.get_loc(photo)]=lab
                        initial=np.sum(ygroup==major)
                        if count<initial:continue
                        available=[i for i in range(52) if group[i] not in (5445,5568,5890)]
                        if count-initial>len(available):continue
                        for i in available[:count-initial]:ygroup[i]=major
                        ground=np.r_[truth,ygroup]
                        original=adjusted_rand_score(ground,before)
                        for method,code in methods.items():
                            cut=code[x]!=code[y]
                            result=adjusted_rand_score(ground,np.r_[prefix,10000+code])
                            outputs.append(dict(stage=stage,surrounding=surrounding,method=method,majority_name=major,
                                      members=count,repeated5890=repeated,before=original,after=result,delta=result-original,
                                      removed=cut.sum(),correct=(cut&(ygroup[x]!=ygroup[y])).sum(),damaged=(cut&(ygroup[x]==ygroup[y])).sum()))
    pd.DataFrame(outputs).to_csv(DEST/'counterfactual.csv.gz',index=False)
    pd.DataFrame(details).to_csv(DEST/'test_neighbours.csv',index=False)


def summarize():
    g=pd.read_csv(DEST/'groups.csv.gz')
    g['scale']=pd.cut(g['size'],[2,5,11,100],labels=['3–5','6–11','12+'])
    natural=g[(g.known==g['size'])]
    summary=[]
    for (mode,scale,rule),part in natural.groupby(['mode','scale','rule'],observed=True):
        changed=part[part.removed>0]
        summary.append(dict(mode=mode,scale=scale,rule=rule,cases=len(part),distinct_members=part.members.nunique(),
                    changed=len(changed),changed_members=changed.members.nunique(),anchor_combinations=changed.named.nunique(),
                    gained=(part.delta>0).sum(),lost=(part.delta<0).sum(),min_delta=part.delta.min(),max_delta=part.delta.max()))
    pd.DataFrame(summary).to_csv(DEST/'natural_summary.csv',index=False)
    cuts=pd.read_csv(DEST/'removed.csv.gz')
    comp=[]
    for (mode,rule),part in cuts.groupby(['mode','rule']):
        measured=part[part.correct.notna()].drop_duplicates(['a','b'])
        comp.append(dict(mode=mode,rule=rule,known_unique=len(measured),correct_unique=measured.correct.eq(True).sum(),
                         damaged_unique=measured.correct.eq(False).sum()))
    pd.DataFrame(comp).to_csv(DEST/'reviewed_pairs.csv',index=False)
    s=pd.read_csv(DEST/'stress.csv.gz')
    metrics=[]
    trials=[]
    for (r,rule),frame in s.groupby(['regime','rule']):
        metrics.append(dict(regime=r,rule=rule,draws=len(frame),anchors=frame.anchor.nunique(),anchor_pairs=len(frame[['anchor','other']].drop_duplicates()),
                changed=(frame.removed>0).sum(),gained=(frame.delta>0).sum(),lost=(frame.delta<0).sum(),mean_ari=frame.delta.mean(),
                minimum=frame.delta.min(),maximum=frame.delta.max(),damaged=int(frame.damaged.sum())))
        for leave in sorted(set(frame.anchor)|set(frame.other)):
            sub=frame[frame.anchor.ne(leave)&frame.other.ne(leave)]
            if len(sub):trials.append(dict(regime=r,rule=rule,leave=leave,n=len(sub),mean=sub.delta.mean(),min=sub.delta.min()))
    pd.DataFrame(metrics).to_csv(DEST/'stress_summary.csv',index=False)
    pd.DataFrame(trials).to_csv(DEST/'stress_leave_name_out.csv',index=False)
    full=natural.query("mode=='panel' and size>=12 and rule=='calibrated'")
    # All beneficial natural large conflicts and target effects must be observed.
    live=g.query("panel=='test' and mode=='panel' and size==52 and rule=='calibrated'")
    decision=dict(large_known_conflicts=len(full),independent_named_pairs_helped=full[full.delta>0].named.nunique(),
                  test_107=int(live[live.stage=='107'].removed.item()),test_146=int(live[live.stage=='146'].removed.item()))
    decision['submission_candidate']=bool(decision['independent_named_pairs_helped']>=2 and decision['test_146']>0)
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')


if __name__=='__main__':
    sensitivity()
    summarize()
