"""Test whole same-day turtle merges with independent neighbour and full-member checks."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import turtle_cross_side_evaluation as head
from experiments import turtle_reciprocal_body as body
from experiments import turtle_transfer_evaluation as transfer
from experiments.graphs import META, OUT
from experiments.turtle_cross_side_transfer import DEST as FRESH, FULL, MIX, PRIOR
from experiments.turtle_same_day_body import panels
from experiments.turtle_scute_eval import BIG, options, truth

DEST=OUT/'170_turtle_same_day_consensus'
METHODS=('body125','directed_one_day','agreement')


def models():
    ids,vectors,side=head.inputs()
    meta,pop=head.sources()
    keys,pairs=head.data_for(pop['fit'].index,ids,vectors,side)
    a,b=np.triu_indices(len(keys),1)
    y=meta.identity.loc[keys].to_numpy()
    cols=head.FIELDS['directed']
    new=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(pairs[cols],y[a]==y[b])
    pairs=pd.read_csv(body.SCUTES/'fit_pairs.csv.gz')
    prior=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(pairs[body.FIELDS],truth(meta,pairs))
    cut=json.loads((body.DEST/'thresholds.json').read_text())['union']
    return prior,cut,new


def sparse(parent,test,rng):
    sizes=test.value_counts().to_numpy()
    select=[]
    for _,g in parent.groupby(parent,sort=True):
        n=min(len(g),rng.choice(sizes))
        select.extend(rng.choice(g.index,n,replace=False))
    given=parent.loc[select]
    need=500-len(given)
    add=[]
    for who in rng.permutation(test.unique()):
        pool=test.index[test==who]
        n=min(need,len(pool))
        add.extend(rng.choice(pool,n,replace=False))
        need-=n
        if not need:
            break
    assert need==0
    return pd.concat(['known_'+given,'test_'+test.loc[add]]).sort_index()


def proposals(parent, spec, raw_banks, head_banks):
    old,cut,new=spec
    ids,body_banks=raw_banks
    meta=META.loc[parent.index]
    dates=meta.date.groupby(parent).agg(['nunique','first'])
    day=dates['first'].where(dates['nunique']==1)
    pairs=body.candidates(parent.index,ids,body_banks)
    pairs['score']=old.predict_proba(pairs[body.FIELDS])[:,1]
    opts=options(pairs[pairs.score>=cut],parent,None)
    choose=opts[opts.score.ge(cut)&opts.one.map(day).eq(opts.two.map(day))]
    body_set={tuple(sorted((r.one,r.two))) for r in choose.itertuples()}
    keys,d=head.data_for(parent.index,*head_banks)
    graph=head.proposals(keys,parent,new.decision_function(d[head.FIELDS['directed']]))
    head_set={tuple(sorted((a,b))) for a,b,s in graph if s>0 and pd.notna(day.at[a]) and day.at[a]==day.at[b]}
    return {'body125':body_set,'directed_one_day':head_set,'agreement':body_set&head_set}


def measure(parent,accepted,detail,save_path=None):
    truth=META.identity.loc[parent.index].dropna()
    members=parent.groupby(parent).groups
    out=parent.to_frame('before')
    observations,reports,drops=[],[],[]
    for name,pairs in accepted.items():
        pred=parent.replace({b:a for a,b in pairs})
        assert parent.nunique()-pred.nunique()==len(pairs)
        out[name]=pred
        added=[]
        for a,b in sorted(pairs):
            xs,ys=members[a],members[b]
            small,large=sorted((len(xs),len(ys)))
            for i,j in product(xs,ys):
                known=i in truth and j in truth
                match=bool(truth.at[i]==truth.at[j]) if known else None
                assert META.date.at[i]==META.date.at[j]
                u,v=sorted((i,j))
                added.append(dict(**detail,method=name,a=u,b=v,one=a,two=b,small=small,large=large,known=known,
                                  correct=match,true_match=truth.at[i] if match else None))
        row=dict(**detail,method=name,photos=len(parent),known_photos=len(truth),merges=len(pairs),pairs=len(added),
                 known=sum(r['known'] for r in added),correct=sum(r['correct'] is True for r in added))
        if len(truth):
            old=parent.loc[truth.index].to_numpy()
            new=pred.loc[truth.index].to_numpy()
            y=truth.to_numpy()
            delta=adjusted_rand_score(y,new)-adjusted_rand_score(y,old)
            row.update(delta=delta,macro_delta=delta/4)
            if detail['rep']==-1 and name=='agreement':
                for ident in np.unique(y):
                    keep=y!=ident
                    drops.append(dict(**detail,method=name,omitted=ident,delta=adjusted_rand_score(y[keep],new[keep])-adjusted_rand_score(y[keep],old[keep])))
        reports.append(row)
        observations.extend(added)
    if save_path:
        out.to_csv(save_path)
    return reports,observations,drops


def main(part):
    setup=models()
    prior=panels()
    stages=['before_season','after_season']
    if part=='historic':
        groups={n:prior[n] for n in [*BIG,'test']}
        head_inputs=head.inputs()
        seed=170
    else:
        groups={k:pd.read_csv(FRESH/k/'groups.csv',dtype=str).set_index('image_id') for k in [*FULL,*MIX]}
        for f in groups.values():
            f.index=f.index.astype(int)
        head_inputs=transfer.banks()
        seed=1170
    all_ids=pd.Index(sorted(set(prior['test'].index).union(*(set(f.index) for f in groups.values()))))
    raw=(all_ids,body.vectors(all_ids))
    reports,links,drops=[],[],[]
    for index,(name,frames) in enumerate(groups.items()):
        print(name,flush=True)
        for stage in stages:
            parent=frames[stage].astype(str)
            detail=dict(panel=name,stage=stage,rep=-1)
            picked=proposals(parent,setup,raw,head_inputs)
            measures,changed,omitted=measure(parent,picked,detail,DEST/f'{name}_{stage}_predictions.csv')
            reports.extend(measures)
            links.extend(changed)
            drops.extend(omitted)
        if name not in [*FULL,*BIG]:
            continue
        rng=np.random.default_rng(seed+index)
        for rep in range(12):
            parent=sparse(frames.after_season.astype(str),prior['test'].after_season.astype(str),rng)
            given=proposals(parent,setup,raw,head_inputs)
            measures,added,_=measure(parent,given,dict(panel=name,stage='after_season',rep=rep))
            reports.extend(measures)
            links.extend(added)
        print(name,'sparse complete',flush=True)
    pd.DataFrame(reports).to_csv(DEST/f'{part}_evaluation.csv',index=False)
    obs=pd.DataFrame(links)
    obs.to_csv(DEST/f'{part}_pairs.csv.gz',index=False)
    pd.DataFrame(drops).to_csv(DEST/f'{part}_leave_one_out.csv',index=False)
    if part=='historic':
        archive=pd.read_csv(OUT/'125_turtle_same_day_body/added_pairs.csv')
        original=pd.read_csv(PRIOR/'changes.csv.gz')
        checks=[]
        for p in groups:
            for stage in stages:
                prod=obs[(obs.panel==p)&(obs.stage==stage)&(obs.rep==-1)]
                for method in ('body125','directed_one_day'):
                    if method=='body125':
                        compare=archive[(archive.role==p)&(archive.stage==stage)]
                    else:
                        if stage!='after_season':
                            continue
                        x=original[(original.panel==p)&(original.method=='directed')&(original.rule=='fixed_zero')].copy()
                        m=groups[p][stage].astype(str)
                        dates=META.date.loc[m.index].groupby(m).agg(['nunique','first'])
                        day=dates['first'].where(dates['nunique']==1)
                        compare=x[x.one.astype(str).map(day).eq(x.two.astype(str).map(day))]
                    target=set(map(tuple,compare[['a','b']].values))
                    now=set(map(tuple,prod[prod.method==method][['a','b']].values))
                    n=len(target.symmetric_difference(now))
                    checks.append(dict(panel=p,stage=stage,method=method,reference=len(target),differences=n))
                    assert n==0,checks[-1]
        pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)


def summary():
    frames=pd.concat([pd.read_csv(DEST/f'{p}_evaluation.csv') for p in ('historic','extra')])
    pairs=pd.concat([pd.read_csv(DEST/f'{p}_pairs.csv.gz') for p in ('historic','extra')],ignore_index=True)
    output=[]
    analogues=[]
    decisions={}
    for stage in ['before_season','after_season']:
        for method in METHODS:
            c=pairs[(pairs.stage==stage)&(pairs.method==method)]
            e=frames[(frames.stage==stage)&(frames.method==method)]
            target=c[(c.panel=='test')&(c.rep==-1)]
            sizes=target.groupby(['small','large']).size()
            for group,pop in [('historic',c[(c.rep==-1)&c.panel.isin(BIG)]),('natural_new',c[(c.rep==-1)&c.panel.isin(FULL)]),
                              ('natural_mixed',c[(c.rep==-1)&c.panel.isin(MIX)&c.known]),('sparse',c[(c.rep>=0)&c.known])]:
                unique=pop.drop_duplicates(['a','b'])
                output.append(dict(stage=stage,method=method,cohort=group,known=len(unique),correct=int(unique.correct.sum()),
                                   animals=unique.true_match.nunique(),test_pairs=len(target)))
                for (s,l),n in sizes.items():
                    x=pop[(pop.small==s)&(pop.large==l)].drop_duplicates(['a','b'])
                    analogues.append(dict(stage=stage,method=method,small=s,large=l,test_pairs=n,cohort=group,
                                          known=len(x),correct=int(x.correct.sum()),animals=x.true_match.nunique()))
            if method=='agreement':
                new=c[(c.rep==-1)&c.panel.isin(FULL)]
                natural=c[(c.rep==-1)&c.panel.isin([*BIG,*FULL])].drop_duplicates(['a','b'])
                thin=pairs[(pairs.rep>=0)&(pairs.method=='agreement')&pairs.known].drop_duplicates(['a','b'])
                largest=target[['small','large']].drop_duplicates().copy()
                largest['size']=largest.small*largest.large
                top=largest[largest['size']==largest['size'].max()]
                def supported(r):
                    ref=pd.concat([natural,thin]).query('small==@r.small and large==@r.large').drop_duplicates(['a','b'])
                    return len(ref)>0 and ref.correct.mean()>=.95
                decisions[stage]=bool(len(target) and new.true_match.nunique()>=3 and
                    e[(e.rep==-1)&e.panel.isin(FULL)].delta.ge(0).all() and len(natural) and natural.correct.mean()>=.95 and
                    len(thin) and thin.correct.mean()>=.95 and all(supported(r) for r in top.itertuples()))
    pd.DataFrame(output).to_csv(DEST/'summary.csv',index=False)
    pd.DataFrame(analogues).to_csv(DEST/'analogues.csv',index=False)
    (DEST/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(pd.DataFrame(output).query("method=='agreement'").to_string(index=False),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['historic','extra','summary'])
    k=args.parse_args().stage
    summary() if k=='summary' else main(k)
