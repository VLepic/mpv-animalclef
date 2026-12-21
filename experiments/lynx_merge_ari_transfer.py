"""Audit exact adjusted Rand gains of frozen, additive lynx merges."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.lynx_patch_matching import run as patch
from experiments.graphs import META
from experiments import lynx_verified_small_merges as frozen
from experiments.lynx_merge_ari_transfer_panels import DEST, NAMES

MODES=('main','fur','strict')
PRIMARY=('mixed','full_capped',*NAMES)
HELD=(*frozen.HELD,*NAMES)
EPS=1e-12


def comb_pairs(codes):
    counts=np.bincount(codes)
    return int(np.dot(counts,counts-1)//2)


def base_counts(truth,base,cell,take):
    truth,base,cell=[a[take] for a in (truth,base,cell)]
    n=len(cell)
    T,P,I=(comb_pairs(v) for v in (truth,base,cell))
    total=n*(n-1)//2
    if not total:
        return n,T,P,I,np.nan,np.nan,np.nan
    q=T/total
    den=.5*(T+P)-q*P
    r=(I-q*P)/den if den else 1.
    return n,T,P,I,q,den,r


def gain(counts,k,t):
    n,T,P,I,q,den,r=counts
    cutoff=q+(.5-q)*r
    newden=den+(.5-q)*k
    if not k:
        return 0.,0.,0.
    if not newden:
        return 1-r,0.,0.
    pos=t*(1-cutoff)/newden
    neg=-(k-t)*cutoff/newden
    return pos+neg,pos,neg


def orientation_signature(arr):
    return ','.join(f'{key}={n}' for key,n in sorted(Counter(arr).items()))


def views(a,b):
    if a in ('left','right') and b in ('left','right'):
        return 'same_flank' if a==b else 'opposite_flanks'
    return 'includes_other_view'


class Panel:
    def __init__(self,name,old_proposals,cuts,fur_threshold):
        self.name=name
        if name in NAMES:
            source=pd.read_csv(DEST/f'{name}_predictions.csv').set_index('image_id')
            self.base=pd.factorize(source.parent63)[0]
            proposals=pd.read_csv(DEST/f'{name}_proposals.csv.gz')
            evidence=pd.read_csv(DEST/f'{name}_local_pairs.csv')
        else:
            source=pd.read_csv(frozen.DEST/f'{name}_predictions.csv').set_index('image_id')
            self.base=source.original.to_numpy()
            proposals=old_proposals[old_proposals.panel==name]
            evidence=frozen.inputs(name)[2]
        self.ids=source.index
        self.labels=META.identity.loc[self.ids]
        self.known=self.labels.notna().to_numpy()
        self.t=pd.factorize(self.labels[self.known])[0]
        self.codes=self.base[self.known]
        self.cell=pd.factorize(pd.MultiIndex.from_arrays([self.codes,self.t]))[0]
        self.orient=META.orientation.loc[self.ids].fillna('unknown').to_numpy()
        self.methods,self.groups,self.edges={},{},{}
        direct={(r.i,r.j):np.log1p(r.lg)+.25*np.log1p(r.hardnet_10) for r in evidence.itertuples()}
        for mode in MODES:
            branch='main' if mode=='fur' else mode
            accepted=proposals[proposals['mutual_'+branch]&proposals.score.ge(cuts[branch])]
            if mode=='fur':
                accepted=accepted[accepted.geometry_max.ge(fur_threshold)]
            target=self.base.copy()
            assigned,groups,edges=set(),[],[]
            for rule in accepted.itertuples():
                a,b=[np.flatnonzero(self.base==code) for code in (rule.one,rule.two)]
                assert assigned.isdisjoint([rule.one,rule.two])
                assigned.update([rule.one,rule.two])
                target[b]=rule.one
                names=sorted([orientation_signature(self.orient[a]),orientation_signature(self.orient[b])])
                sig='|'.join(names)
                counts='x'.join(str(x) for x in sorted([len(a),len(b)]))
                group_id=f'{rule.one}/{rule.two}'
                rows=[]
                for ii in a:
                    for jj in b:
                        i,j=sorted([ii,jj])
                        m=direct.get((i,j),np.nan)
                        known=bool(self.known[i] and self.known[j])
                        right=self.labels.iloc[i]==self.labels.iloc[j] if known else None
                        rows.append(dict(panel=name,method=mode,group=group_id,i=i,j=j,
                                         a=self.ids[i],b=self.ids[j],known=known,correct=right,
                                         identity=self.labels.iloc[i] if known and right else None,
                                         group_size=counts,anatomy=sig,views=views(self.orient[i],self.orient[j]),
                                         local_measured=np.isfinite(m),local_strong=bool(m>=fur_threshold),
                                         group_local=rule.geometry_coverage>0,group_strong=rule.geometry_max>=fur_threshold))
                edges.extend(rows)
                groups.append(dict(panel=name,method=mode,group=group_id,size=len(rows),group_size=counts,anatomy=sig,
                                   known=sum(v['known'] for v in rows),correct=sum(bool(v['correct']) for v in rows if v['known']),
                                   local=float(rule.geometry_coverage),strong=bool(rule.geometry_max>=fur_threshold)))
            if mode!='fur':
                assert adjusted_rand_score(source[mode],target)==1
            self.methods[mode]=target
            self.groups[mode]=pd.DataFrame(groups,columns=['panel','method','group','size','group_size','anatomy','known','correct','local','strong'])
            self.edges[mode]=pd.DataFrame(edges,columns=['panel','method','group','i','j','a','b','known','correct','identity','group_size','anatomy','views','local_measured','local_strong','group_local','group_strong'])

    def known_edges(self,mode):
        e=self.edges[mode]
        e=e[e.known.eq(True)]
        mapping=np.cumsum(self.known)-1
        return mapping[e.i.to_numpy(dtype=int)],mapping[e.j.to_numpy(dtype=int)],e.correct.to_numpy(dtype=bool)

    def evaluate(self,mask,edges,counts=None):
        c=base_counts(self.t,self.codes,self.cell,mask) if counts is None else counts
        u,v,truth=edges
        take=mask[u]&mask[v]
        k=int(take.sum())
        t=int((take & truth).sum())
        delta,pos,neg=gain(c,k,t)
        return dict(n=c[0],k=k,tp=t,delta=delta,positive=pos,negative=neg)

    def full(self,mode):
        mask=np.ones(len(self.t),bool)
        edges=self.known_edges(mode)
        c=base_counts(self.t,self.codes,self.cell,mask)
        f=self.evaluate(mask,edges,c)
        if len(mask):
            check=adjusted_rand_score(self.t,self.methods[mode][self.known])
            assert abs(check-c[-1]-f['delta'])<1e-10
            assert np.isclose(c[-1],adjusted_rand_score(self.t,self.codes))
        return dict(panel=self.name,method=mode,**f,true_pairs=c[1],predicted_pairs=c[2],agreement_pairs=c[3],
                    base_ari=c[-1],break_even=c[4]+(.5-c[4])*c[-1],one_right=gain(c,1,1)[0],one_wrong=gain(c,1,0)[0])


def masks(y,rng,scheme,fraction):
    n=len(y)
    if scheme=='animals':
        units=np.unique(y)
        return np.isin(y,rng.choice(units,max(1,round(len(units)*fraction)),replace=False))
    if scheme=='photos':
        ans=np.zeros(n,bool)
        ans[rng.choice(n,round(n*fraction),replace=False)]=True
        return ans
    groups=[np.flatnonzero(y==v) for v in np.unique(y)]
    exact=np.array([len(g)*fraction for g in groups])
    planned=np.floor(exact).astype(int)
    extra=round(n*fraction)-planned.sum()
    if extra:
        rem=exact-planned
        planned[rng.choice(len(groups),size=extra,replace=False,p=rem/rem.sum())]+=1
    ans=np.zeros(n,bool)
    for group,k in zip(groups,planned):
        ans[rng.choice(group,k,replace=False)]=True
    return ans


def simulations(panel):
    cases={mode:panel.known_edges(mode) for mode in MODES}
    records=[]
    for scheme in ('photos','stratified','animals'):
        for fraction in (.1,.25,.5):
            seed=int.from_bytes(hashlib.sha256(f'189/{panel.name}/{scheme}/{fraction}'.encode()).digest()[:4],'big')
            rng=np.random.default_rng(seed)
            for draw in range(256):
                first=masks(panel.t,rng,scheme,fraction)
                for other,take in enumerate((first,~first)):
                    c=base_counts(panel.t,panel.codes,panel.cell,take)
                    for mode,edges in cases.items():
                        e=panel.evaluate(take,edges,c)
                        if draw==0:
                            ref=adjusted_rand_score(panel.t[take],panel.codes[take])
                            predicted=panel.methods[mode][panel.known][take]
                            assert abs(e['delta']-(adjusted_rand_score(panel.t[take],predicted)-ref))<1e-10
                        records.append((panel.name,mode,scheme,round(1-fraction,2) if other else fraction,
                                        draw,other,e['n'],e['k'],e['tp'],e['delta'],e['delta']/4))
        for mode in MODES:
            e=panel.full(mode)
            records.append((panel.name,mode,scheme,1.,0,0,e['n'],e['k'],e['tp'],e['delta'],e['delta']/4))
    return records


def conditioned(panels):
    rows=[]
    for name in HELD:
        pop=panels[name]
        for mode in MODES:
            e=pop.edges[mode]
            test=panels['test'].edges[mode]
            categories={'all':np.ones(len(e),bool),
                        'test_sizes':e.group_size.isin(test.group_size),
                        'test_anatomy_and_size':e.anatomy.isin(test.anatomy),
                        'group_local':e.group_local.eq(True),'group_unmeasured':e.group_local.eq(False),
                        'group_strong_local':e.group_strong.eq(True),
                        'edge_local':e.local_measured.eq(True),'edge_unmeasured':e.local_measured.eq(False),
                        'edge_strong_local':e.local_strong.eq(True)}
            categories.update({v:e.views.eq(v) for v in ('same_flank','opposite_flanks','includes_other_view')})
            mask=np.ones(len(pop.t),bool)
            c=base_counts(pop.t,pop.codes,pop.cell,mask)
            for label,valid in categories.items():
                known=e[valid & e.known.eq(True)]
                k=len(known)
                t=int(known.correct.eq(True).sum())
                delta,pos,neg=gain(c,k,t)
                # For edge-only categories this is a pair-count counterfactual, potentially nontransitive.
                rows.append(dict(panel=name,method=mode,category=label,k=k,tp=t,fp=k-t,delta=delta,
                                 positive=pos,negative=neg,groups=known.group.nunique()))
    return pd.DataFrame(rows)


def cohort_overlap(panels):
    rows=[]
    for new in NAMES:
        p=panels[new]
        for old in [*frozen.HELD,*[s for s in NAMES if s!=new]]:
            q=panels[old]
            rows.append(dict(panel=new,compared_to=old,shared_identities=len(set(p.labels.dropna())&set(q.labels.dropna())),
                             shared_known_images=len(set(p.ids[p.known])&set(q.ids[q.known])),
                             shared_competition_images=len(set(p.ids[~p.known])&set(q.ids[~q.known]))))
    return pd.DataFrame(rows)


def main():
    old=pd.read_csv(frozen.DEST/'proposals.csv.gz')
    cuts=json.loads((frozen.DEST/'cuts.json').read_text())
    threshold=json.loads((patch.DEST/'lightglue_metrics.json').read_text())['lightglue_plus_hardnet_10']['threshold']
    panels={p:Panel(p,old,cuts,threshold) for p in (*HELD,'test')}
    full,leaves,sim,all_edges,all_groups=[],[],[],[],[]
    for name,p in panels.items():
        for mode in MODES:
            all_edges.append(p.edges[mode])
            all_groups.append(p.groups[mode])
            if name=='test':
                continue
            full.append(p.full(mode))
            edges=p.known_edges(mode)
            names=pd.factorize(p.labels[p.known])[1]
            for i,animal in enumerate(names):
                take=p.t!=i
                e=p.evaluate(take,edges)
                leaves.append(dict(panel=name,method=mode,excluded=animal,**e))
        if name!='test':
            sim.extend(simulations(p))
        print('measured',name,flush=True)
    full=pd.DataFrame(full)
    full.to_csv(DEST/'exact_ari.csv',index=False)
    sens=pd.DataFrame(leaves)
    sens.to_csv(DEST/'leave_one_out.csv',index=False)
    groups=pd.concat(all_groups,ignore_index=True)
    groups.to_csv(DEST/'groups.csv',index=False)
    edges=pd.concat(all_edges,ignore_index=True)
    edges.to_csv(DEST/'pairs.csv.gz',index=False)
    conditioned(panels).to_csv(DEST/'conditioned.csv',index=False)
    cohort_overlap(panels).to_csv(DEST/'overlap.csv',index=False)
    detail=pd.DataFrame(sim,columns=['panel','method','scheme','fraction','draw','complement','n','added','correct','delta','delta_four_species'])
    detail.to_csv(DEST/'public_splits.csv.gz',index=False)
    summary=detail.groupby(['panel','method','scheme','fraction']).agg(count=('delta','size'),mean=('delta','mean'),median=('delta','median'),
            worst=('delta','min'),best=('delta','max'),loss=('delta',lambda s:(s < -EPS).mean()),
            tie=('delta',lambda s:(s.abs()<=EPS).mean()),win=('delta',lambda s:(s>EPS).mean()),
            lowest10=('delta',lambda s:s.quantile(.1)),rounding_scale=('delta',lambda s:(s.abs()/4<.000005).mean())).reset_index()
    summary.to_csv(DEST/'public_risk.csv',index=False)
    test=panels['test']
    original=frozen.competition()
    decision=[]
    for mode in MODES:
        f=full[full.method==mode].set_index('panel')
        d=sens[(sens.method==mode)&sens.panel.isin(PRIMARY)]
        public=summary[(summary.method==mode)&summary.panel.isin(PRIMARY)]
        half=public[public.fraction.eq(.5)].loss.max()
        quarter=public[public.fraction.eq(.25)].loss.max()
        sub=edges[(edges.method==mode)&edges.panel.isin(HELD)&edges.known.eq(True)].drop_duplicates(['a','b'])
        correct=sub[sub.correct.eq(True)]
        cross=test.edges[mode]
        parent84=frozen.read(frozen.DEST/'test_predictions.csv').parent84
        beyond=int((parent84.loc[cross.a].to_numpy()!=parent84.loc[cross.b].to_numpy()).sum())
        rules=dict(main_panels_positive=bool(f.loc[list(PRIMARY),'delta'].gt(EPS).all()),older_nonnegative=bool(f.delta.ge(-EPS).all()),
                   leave_animal_out=bool(d.delta.ge(-EPS).all()),half_loss=bool(half<=.05),quarter_loss=bool(quarter<=.10),
                   at_least_three_identities=bool(correct.identity.nunique()>=3),new_test_relation=bool(beyond>0))
        part=test.methods[mode]
        dest=original.copy()
        for value in np.unique(part):
            ids=test.ids[part==value]
            if len(np.unique(test.base[part==value]))>1:
                dest.loc[ids,'cluster']=original.loc[ids[0],'cluster']
        assert adjusted_rand_score(part,dest.cluster.loc[test.ids])==1
        csv={'main':'rysi_mala_slouceni_overena_miew_a_megadescriptorem.csv','strict':'rysi_mala_slouceni_se_shodou_vsech_pohledu.csv',
             'fur':'rysi_mala_slouceni_potvrzena_mistni_kresbou.csv'}[mode]
        dest.to_csv(DEST/csv)
        decision.append(dict(method=mode,qualified=all(rules.values()),criteria=rules,correct_distinct=len(correct),
                             wrong_distinct=len(sub)-len(correct),beneficiaries=correct.identity.nunique(),
                             largest_half_loss=half,largest_quarter_loss=quarter,worst_leave_out=d.delta.min(),
                             test_added=len(cross),new_beyond84=beyond,csv=csv))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    primary=next(d for d in decision if d['method']=='main')
    candidate=DEST/primary['csv']
    raw=frozen.WINNER/json.loads((frozen.WINNER/'plan.json').read_text())['filename']
    exported=pd.read_csv(candidate).set_index('image_id')
    assert exported.index.equals(original.index) and exported.cluster.drop(test.ids).equals(original.cluster.drop(test.ids))
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest(candidate)==digest(frozen.DEST/'local_main.csv')
    before=original.cluster.loc[test.ids].to_numpy()
    after=exported.cluster.loc[test.ids].to_numpy()
    i,j=np.triu_indices(len(before),1)
    added=int(((before[i]!=before[j])&(after[i]==after[j])).sum())
    removed=int(((before[i]==before[j])&(after[i]!=after[j])).sum())
    assert added==primary['test_added'] and removed==0
    counts=pd.Series(after).value_counts()
    manifest=dict(filename=candidate.name,base=str(raw.relative_to(frozen.OUT.parent)),
                  base_sha256=digest(raw),parent_ref=59720272,sha256=digest(candidate),
                  changed_species={'LynxID2025':dict(images=len(after),previous_groups=len(set(before)),
                      groups=len(counts),largest=int(counts.max()),added_pairs=added,removed_pairs=removed,
                      agreement_with_base=float(adjusted_rand_score(before,after)))})
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
