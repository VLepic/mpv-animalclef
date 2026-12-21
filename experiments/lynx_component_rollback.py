"""Choose between partitions 84 and 135 only on whole disagreement components."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lynx_patch_matching import run as patch
from experiments.graphs import META, OUT
from experiments.lynx_markov_flow import probability

DEST=OUT/'181_lynx_component_rollback'
OLD=OUT/'84_lynx_full_panel'
BODY=OUT/'135_lynx_masked_miew'
CAPPED=OUT/'136_lynx_population_transfer'
DEV=OUT/'156_lynx_group_gallery'
MIX=OUT/'164_lynx_mixed_neighbours'
TRAIN=tuple(f'train_{i}' for i in range(4))
CAL=tuple(f'cal_{i}' for i in range(4))
MIXED=tuple(f'panel_{letter}_mix{i}' for letter in 'ab' for i in (0,1))
TESTED=('mixed','full_capped','unseen','panel_a','panel_b',*MIXED,'test')
THRESHOLDS=(.5,.6,.7,.8,.9,.95)
EPS=1e-12


def read(path):
    return pd.read_csv(path).set_index('image_id')


def inputs(name):
    if name in (*TRAIN,*CAL):
        f=read(DEV/f'{name}_parents.csv')
        base,adapted=f.parent84,f.parent135
        local=DEV/f'{name}_local_pairs.csv'
    elif name in MIXED or name in ('panel_a','panel_b'):
        f=read(MIX/f'{name}_predictions.csv')
        base,adapted=f.parent84,f.parent135
        local=MIX/f'{name}_local_pairs.csv'
    else:
        folder=CAPPED if name=='full_capped' else BODY
        f=read(folder/f'{name}_predictions.csv')
        base,adapted=f.before,f.adapted
        if name=='full_capped':
            local=CAPPED/f'{name}_local_pairs.csv'
        elif name=='test':
            local=patch.DEST/'competition/pair_scores.csv'
        else:
            local=OLD/f'{name}_local_pairs.csv'
            assert read(OLD/f'{name}_parent.csv').index.equals(f.index)
    measured=pd.read_csv(local)
    assert ((measured.i>=0)&(measured.i<measured.j)&(measured.j<len(f))).all() and not measured.duplicated(['i','j']).any()
    if name=='test':
        assert np.array_equal(f.index[measured.i],measured.image_id_a) and np.array_equal(f.index[measured.j],measured.image_id_b)
        for folder,v in ((OLD,base),(BODY,adapted)):
            manifest=json.loads((folder/'manifest.json').read_text())
            contest=read(folder/manifest['filename']).cluster.loc[f.index]
            assert adjusted_rand_score(contest,v)==1.
    return base,adapted,measured


def parts(p,q):
    a,b=pd.factorize(p)[0],pd.factorize(q)[0]
    offset=a.max()+1
    graph=coo_matrix((np.ones(len(a)),(a,b+offset)),shape=(offset+b.max()+1,)*2)
    return connected_components(graph,directed=False)[1][a]


def pairset(labels,i,j):
    return labels[i]==labels[j]


def score_counts(tp,p,t,n):
    if n<2:
        return np.nan
    exp=t*p/(n*(n-1)/2)
    denominator=(t+p)/2-exp
    return (tp-exp)/denominator if denominator else 1.


def feature_row(component,positions,x,y,probabilities,geometry,threshold):
    i,j=np.triu_indices(len(positions),1)
    i,j=positions[i],positions[j]
    same84,same135=pairset(x,i,j),pairset(y,i,j)
    delta=same84!=same135
    if not delta.any():
        return None,None
    row=dict(component=component,photos=len(positions),edits=int(delta.sum()),log_images=np.log1p(len(positions)),
             log_groups84=np.log1p(len(np.unique(x[positions]))),log_groups135=np.log1p(len(np.unique(y[positions]))))
    for label,mask in [('add',same84&delta),('drop',same135&delta)]:
        a,b=i[mask],j[mask]
        p=probabilities[a,b]
        geo=geometry[a,b]
        seen=geo[np.isfinite(geo)]
        row[label+'_count']=np.log1p(len(a))
        row[label+'_mean_probability']=p.mean() if len(a) else np.nan
        for quantile in (.1,.9):
            row[label+'_quantile'+str(quantile)]=np.quantile(p,quantile) if len(a) else np.nan
        row[label+'_geom_coverage']=len(seen)/len(a) if len(a) else np.nan
        row[label+'_geom_max']=seen.max() if len(seen) else np.nan
        row[label+'_geom_mean']=seen.mean() if len(seen) else np.nan
        row[label+'_geom_strong_fraction']=np.mean(seen>=threshold) if len(seen) else np.nan
    return row,(i[delta],j[delta],same84[delta])


class Case:
    def __init__(self,name,bank,models,geometric_limit):
        base,body,local=inputs(name)
        self.name=name
        self.ids=base.index
        self.x=pd.factorize(base)[0]
        self.y=pd.factorize(body)[0]
        self.group=parts(self.x,self.y)
        self.truth=META.identity.loc[self.ids]
        self.known=self.truth.notna().to_numpy()
        self.t=pd.factorize(self.truth)[0]
        prob=probability(base,*bank,models)
        replay=fcluster(linkage(1-prob,method='average'),.7,criterion='distance')
        assert adjusted_rand_score(replay,self.y)==1,name
        n=len(base)
        i,j=np.triu_indices(n,1)
        p=np.zeros((n,n),'f')
        p[i,j]=prob
        geometry=np.full((n,n),np.nan)
        geometry[local.i,local.j]=np.log1p(local.lg)+.25*np.log1p(local.hardnet_10)
        if name=='test':
            disagree=pairset(self.x,i,j)!=pairset(self.y,i,j)
            a,b=i[disagree],j[disagree]
            self.audit=pd.DataFrame(dict(image_id_a=self.ids[a],image_id_b=self.ids[b],
                                         component=self.group[a],same84=pairset(self.x,a,b),
                                         same135=pairset(self.y,a,b),probability135=p[a,b],
                                         local_score=geometry[a,b]))
        keep=self.known[i]&self.known[j]
        truth=pairset(self.t,i,j)&keep
        before=pairset(self.y,i,j)&keep
        self.totals=(int((truth&before).sum()),int(before.sum()),int(truth.sum()),int(self.known.sum()))
        self.start=score_counts(*self.totals)
        if self.known.any():
            assert np.isclose(self.start,adjusted_rand_score(self.t[self.known],self.y[self.known]))
        rows=[]
        for k,pos in pd.Series(self.group).groupby(self.group).groups.items():
            pos=np.asarray(pos)
            row,changed=feature_row(k,pos,self.x,self.y,p,geometry,geometric_limit)
            if row is None:
                continue
            u,v,added=changed
            observe=self.known[u]&self.known[v]
            same=self.t[u]==self.t[v]
            sign=np.where(added,1,-1)
            dp=int(sign[observe].sum())
            dt=int(sign[observe&same].sum())
            tp,total,t,n_known=self.totals
            row.update(panel=name,known_changed=int(observe.sum()),dp=dp,dt=dt,
                       marginal=score_counts(tp+dt,total+dp,t,n_known)-self.start)
            rows.append(row)
        self.frame=pd.DataFrame(rows)
        self.frame['target']=self.frame.marginal.gt(EPS).where(self.frame.known_changed>0)
        self.repro=dict(panel=name,photos=len(self.ids),known=self.known.sum(),components=len(np.unique(self.group)),
                        discordant=len(rows),local_measured=len(local),reproduction_ari=1)

    def partition(self,selected):
        take=np.isin(self.group,self.frame.component.to_numpy()[selected])
        return np.where(take,self.x+self.y.max()+1,self.y)

    def metrics(self,select):
        tp,total,t,n=self.totals
        chosen=self.frame[select]
        ari=score_counts(tp+chosen.dt.sum(),total+chosen.dp.sum(),t,n)
        return ari-self.start

    def oracle(self):
        if not self.known.any():
            return None
        tp,total,t,n=self.totals
        q=t/(n*(n-1)/2)
        ari=self.start
        for _ in range(len(self.frame)+2):
            gain=self.frame.dt-q*self.frame.dp-ari*(.5-q)*self.frame.dp
            select=gain.gt(EPS)
            highest=self.start+self.metrics(select)
            if abs(highest-ari)<EPS:
                assert highest+EPS>=self.start+max(0,self.metrics(np.ones(len(self.frame),bool)))
                if len(self.frame)<=11:
                    flags=(np.arange(2**len(self.frame))[:,None]>>np.arange(len(self.frame)))&1
                    changed_tp=tp+flags@self.frame.dt.to_numpy()
                    changed_p=total+flags@self.frame.dp.to_numpy()
                    brute=(changed_tp-q*changed_p)/((t+changed_p)/2-q*changed_p)
                    assert np.isclose(np.max(brute),highest)
                return select.to_numpy()
            assert highest>ari
            ari=highest
        raise AssertionError('component optimum did not converge')

    def report(self,select,method,sensitivity):
        pred=self.partition(select)
        x,y=self.x,self.y
        i,j=np.triu_indices(len(x),1)
        orig84,orig135,new=[pairset(v,i,j) for v in (x,y,pred)]
        changed=orig135!=new
        sizes=self.frame.loc[select,'edits']
        assert np.sum(changed)==sizes.sum()
        output=dict(panel=self.name,method=method,photos=len(x),known=int(self.known.sum()),
                    components=len(self.frame),restored=int(select.sum()),changed=int(changed.sum()),
                    added=int((new&~orig135).sum()),removed=int((~new&orig135).sum()),
                    remaining_from84=int((orig84!=new).sum()),largest_component_fraction=sizes.max()/sizes.sum() if len(sizes) else 0)
        if self.known.any():
            valid=self.known
            base,b,new_ari=[adjusted_rand_score(self.t[valid],v[valid]) for v in (x,y,pred)]
            assert abs(self.metrics(select)-(new_ari-b))<1e-10
            have=valid[i]&valid[j]&changed
            same=self.t[i]==self.t[j]
            correct=have&(new==same)
            output.update(ari84=base,ari135=b,ari=new_ari,delta84=new_ari-base,delta135=new_ari-b,
                          known_changed=int(have.sum()),correct_new_decisions=int(correct.sum()))
            known_correct_added=have&new&same
            winner=pd.Series(self.t[i[known_correct_added]]).value_counts()
            output['largest_correct_added_animal_fraction']=winner.max()/winner.sum() if len(winner) else 0.
            if method in ('geometry','geometry_fixed'):
                for animal in np.unique(self.t[valid]):
                    use=valid&(self.t!=animal)
                    v=adjusted_rand_score(self.t[use],pred[use])-adjusted_rand_score(self.t[use],y[use])
                    sensitivity.append(dict(panel=self.name,method=method,omitted=self.truth.iloc[np.flatnonzero(self.t==animal)[0]],delta135=v))
        return output,pred


def train(cases):
    dev=pd.concat([cases[k].frame for k in TRAIN])
    fields=[c for c in dev if c.startswith(('log_','add_','drop_'))]
    models={}
    tuning=[]
    thresholds={}
    for name in ('geometry','probability'):
        cols=[k for k in fields if name=='geometry' or '_geom_' not in k]
        x=dev[cols]
        weights=(1/dev.panel.map(dev.panel.value_counts())).to_numpy()
        weights=weights*(len(dev)/weights.sum())
        pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                           StandardScaler(),LogisticRegression(C=.3,max_iter=500))
        assert dev.target.notna().all()
        pipe.fit(x,dev.target.astype(bool),logisticregression__sample_weight=weights)
        models[name]=(pipe,cols)
        candidates=[]
        for cut in THRESHOLDS:
            gains=[]
            changes=0
            for key in CAL:
                pop=cases[key]
                select=pipe.predict_proba(pop.frame[cols])[:,1]>=cut
                gain=pop.metrics(select)
                gains.append(gain)
                edits=int(pop.frame.loc[select,'edits'].sum())
                changes+=edits
                tuning.append(dict(method=name,cut=cut,panel=key,delta135=gain,edits=edits))
            if min(gains)>=-EPS and np.mean(gains)>EPS:
                candidates.append((np.mean(gains),-changes,cut))
        thresholds[name]=float(max(candidates)[2]) if candidates else None
    return models,thresholds,tuning


def main():
    with np.load(BODY/'vectors.npz') as data:
        vectors=dict(data)
    ids=pd.Index(vectors.pop('ids'))
    pair_models=joblib.load(BODY/'pair_models.joblib')
    geometric_limit=json.loads((patch.DEST/'lightglue_metrics.json').read_text())['lightglue_plus_hardnet_10']['threshold']
    bank=(ids,vectors)
    cases={key:Case(key,bank,pair_models,geometric_limit) for key in (*TRAIN,*CAL)}
    train_names=set().union(*(set(cases[k].truth.dropna()) for k in TRAIN))
    cal_names=set().union(*(set(cases[k].truth.dropna()) for k in CAL))
    assert train_names.isdisjoint(cal_names)
    models,cuts,tuning=train(cases)
    (DEST/'cuts.json').write_text(json.dumps(cuts,indent=2)+'\n')
    pd.DataFrame(tuning).to_csv(DEST/'calibration.csv',index=False)
    for name in TESTED:
        cases[name]=Case(name,bank,pair_models,geometric_limit)
        assert not (set(cases[name].truth.dropna()) & (train_names|cal_names))
    summaries,drop,decisions=[],[],[]
    for name,pop in cases.items():
        frame=pop.frame.copy()
        sets={'always135':np.zeros(len(frame),bool),'always84':np.ones(len(frame),bool)}
        for rule,(model,cols) in models.items():
            p=model.predict_proba(frame[cols])[:,1]
            frame[rule+'_probability']=p
            sets[rule]=p>=cuts[rule] if cuts[rule] is not None else np.zeros(len(frame),bool)
            sets[rule+'_fixed']=p>=.5
        if pop.known.any():
            sets['oracle']=pop.oracle()
        output=pd.DataFrame(index=pop.ids)
        for rule,sel in sets.items():
            report,pred=pop.report(sel,rule,drop)
            summaries.append(report)
            output[rule]=pred
            frame['use84_'+rule]=sel
        output.to_csv(DEST/f'{name}_predictions.csv')
        if name=='test':
            audit=pop.audit.copy()
            for rule in ('geometry','geometry_fixed','probability','probability_fixed'):
                audit['restore84_'+rule]=audit.component.isin(frame.loc[sets[rule],'component'])
            audit.to_csv(DEST/'test_pair_decisions.csv.gz',index=False)
        decisions.append(frame)
        print(name,len(pop.frame),'changing components',flush=True)
    stats=pd.DataFrame(summaries)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(drop).to_csv(DEST/'leave_one_out.csv',index=False)
    pd.concat(decisions).to_csv(DEST/'components.csv.gz',index=False)
    pd.DataFrame([c.repro for c in cases.values()]).to_csv(DEST/'reproduction.csv',index=False)
    validation=stats.query("method=='geometry'").set_index('panel')
    t=validation.loc['test']
    required=validation.loc[['mixed','full_capped','unseen'],'delta135'].gt(0).all() and validation.loc[list(MIXED),'delta135'].ge(-EPS).all()
    decision=dict(qualified=bool(required and t.changed>0 and t.remaining_from84>0),test_changes=int(t.changed),remaining_from84=int(t.remaining_from84))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(validation.loc[list(TESTED),['restored','changed','delta84','delta135']].to_string(),flush=True)


if __name__=='__main__':
    main()
