"""Split only fully identified conflicting groups, using independently registered photographs."""
from functools import lru_cache
from itertools import combinations
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import visual_recaptures as image
from experiments.visual_recaptures_eval import META,panels,check_test,evidence
from experiments.salamander_anchor_opportunities import DEST,STRESS

RULES=('pair','complete','verified_third')


class Targeted:
    def __init__(self):
        self.gallery=META[(META.dataset=='SalamanderID2025') & META.identity.notna()]
        keys,self.gray,self.masks=image.inputs('salamander')
        self.keys=pd.Index(keys)
        self.native=image.normal(image.thumbnails(self.gray,self.masks).reshape(len(keys),-1))
        thumb=self.native.reshape(-1,20,20)
        self.flipped=thumb[:,:,::-1].reshape(len(keys),-1)
        self.measured={}
        self.archived=pd.read_csv(image.DEST/'salamander_pairs.csv.gz').set_index(['a','b'])
        assert self.archived.index.is_unique

    @lru_cache(maxsize=256)
    def feature(self,position,mirrored):
        gray,mask=self.gray[position],self.masks[position]
        if mirrored:
            gray,mask=gray[:,::-1],mask[:,::-1]
        return image.feature(np.ascontiguousarray(gray),np.ascontiguousarray(mask))

    def measure(self,a,b):
        key=tuple(sorted([a,b]))
        if key in self.measured:
            return self.measured[key]
        i,j=self.keys.get_indexer(key)
        mirror=int(np.dot(self.native[i],self.flipped[j])>np.dot(self.native[i],self.native[j]))
        l,r=self.feature(i,False),self.feature(j,mirror)
        transform=image.transform(l,r)
        options=[]
        for mode,mat in [('crop',None),('registered',transform)]:
            if mode=='registered' and mat is None:continue
            val=image.photometry(l[2],r[2],mat)
            strict,loose=image.gates(val)
            options.append(((strict,loose,val[1]+val[2]),mode,val))
        (strict,loose,_),mode,measure=max(options,key=lambda row:row[0])
        rec=dict(a=key[0],b=key[1],mirror=mirror,mode=mode,**dict(zip(image.METRICS,measure,strict=True)),strict=strict,loose=loose,
                 archived=key in self.archived.index)
        if rec['archived']:
            prior=self.archived.loc[key]
            assert bool(prior.strict)==bool(strict) and bool(prior.loose)==bool(loose)
            assert np.allclose([prior[f] for f in image.METRICS],measure,atol=.00001)
        self.measured[key]=rec
        return rec

    def assign(self,query,members,named,panel_ids,tag):
        tested=[]
        matches=set()
        for name in sorted(set(named.values())):
            refs=self.gallery.index[self.gallery.identity.eq(name)].difference(panel_ids)
            targets=[(k,'held_anchor') for k in members if named.get(k)==name]+[(k,'gallery') for k in refs]
            for ref,source in targets:
                proof=self.measure(query,ref)
                if proof['strict']:matches.add(name)
                tested.append(dict(**tag,query=query,reference=ref,name=name,source=source,**proof))
        return next(iter(matches)) if len(matches)==1 else None,tested


def cases():
    for panel,frame in panels('salamander'):
        if panel=='test':check_test('salamander',frame)
        yield '187',panel,frame
        if panel in ('holdout','new0','new1'):
            # Keep each frozen original group intact. Only the other groups'
            # labelled photos can become additional references for a given fold.
            for stage in frame:
                bins=[[] for _ in range(5)]
                for members in frame.groupby(stage,sort=False).groups.values():
                    token=','.join(map(str,sorted(members))).encode()
                    fold=int.from_bytes(hashlib.sha256(token).digest()[:4],'little')%5
                    bins[fold].extend(members)
                assert sum(map(len,bins))==len(frame) and len(set().union(*bins))==len(frame)
                for fold,ids in enumerate(bins):
                    yield 'groupheld',f'{panel}_fold{fold}',frame.loc[sorted(ids),[stage]]
    for family in ['uniform','body','hsu','joint']:
        for seed in range(6):
            name=f'{family}_{seed}'
            data=pd.read_csv(STRESS/f'{name}.csv').set_index('image_id')
            yield '150',name,data[['cluster']].rename(columns={'cluster':'A_HDBSCAN'})
    for seed in range(6):
        name=f'physical_{seed}'
        data=pd.read_csv(DEST/f'{name}.csv').set_index('image_id')
        yield 'enriched',name,data[['density']].rename(columns={'density':'A_HDBSCAN'})


def run():
    cv2.setNumThreads(1)
    strict=pd.read_csv(image.DEST/'salamander_matches.csv').query('strict')
    assert len(strict)==125
    targeted=Targeted()
    observations=[]; differences=[]; audits=[]; checks=[]; anchors=[]; photo_outputs=[]; groups=[]; comparisons=[]
    for family,panel,frame in cases():
        meta=META.loc[frame.index]
        known=meta.identity.dropna()
        labels=meta.identity
        references,clean,ambiguous,direct,_=evidence(frame,strict)
        for q,names in references.items():
            for n,score in names.items():
                anchors.append(dict(family=family,panel=panel,stages='|'.join(frame.columns),photo=q,name=n,unique=q in clean,score=score,
                                    known=q in known,correct=known.get(q)==n if q in known else None))
        raw_refs={q:set() for q in clean}
        for e in strict.itertuples():
            for q,r in [(e.a,e.b),(e.b,e.a)]:
                if q in clean and r not in frame.index and META.at[r,'identity']==clean[q]:
                    raw_refs[q].add(r)
        assert all(raw_refs.values())
        for stage in frame:
            base=frame[stage].astype(str)
            preds={rule:base.copy() for rule in RULES}
            tracked={rule:[] for rule in RULES}
            count={rule:0 for rule in RULES}
            conflict_count=0
            for key,idx in base.groupby(base,sort=False).groups.items():
                members=sorted(idx)
                names={q:clean[q] for q in members if q in clean}
                if len(set(names.values()))<2:
                    continue
                tag=dict(family=family,panel=panel,stage=stage,group=key)
                conflict_count+=1
                missing=[v for v in members if v not in names]
                has_ambiguity=not ambiguous.isdisjoint(members)
                expanded=names.copy()
                if len(members)==3 and len(missing)==1 and not has_ambiguity:
                    third,inspect=targeted.assign(missing[0],members,names,frame.index,tag)
                    checks.extend(inspect)
                    if third is not None:expanded[missing[0]]=third
                audits.append(dict(**tag,members=len(members),anchors=len(names),names=len(set(names.values())),ambiguous=has_ambiguity,
                                  source_photos='|'.join(f'{v}:{names[v]}' for v in names),unknown='|'.join(map(str,missing)),
                                  targeted_result=expanded.get(missing[0]) if len(missing)==1 else None))
                for rule in RULES:
                    proof=expanded if rule=='verified_third' else names
                    if has_ambiguity or len(proof)!=len(members) or (rule=='pair' and len(members)!=2):
                        continue
                    count[rule]+=1
                    groups.append(dict(**tag,rule=rule,members='|'.join(map(str,members)),names='|'.join(proof[k] for k in members)))
                    for photo in members:
                        preds[rule].at[photo]=f'split195/{key}/{proof[photo]}'
                    for a,b in combinations(members,2):
                        if proof[a]==proof[b]:continue
                        is_known=a in known and b in known
                        entry=dict(**tag,rule=rule,a=a,b=b,known=is_known,correct=bool(known[a]!=known[b]) if is_known else None,
                            actual_a=known.get(a),actual_b=known.get(b),assigned_a=proof[a],assigned_b=proof[b],
                            references_a='|'.join(map(str,sorted(raw_refs.get(a,[])))),references_b='|'.join(map(str,sorted(raw_refs.get(b,[])))))
                        differences.append(entry);tracked[rule].append(entry)
            for rule,result in preds.items():
                explicit=tracked[rule]
                old=base.to_numpy();new=result.to_numpy()
                oldpairs=old[:,None]==old;newpairs=new[:,None]==new
                assert not np.any(~oldpairs&newpairs)
                a,b=np.where(np.triu(oldpairs&~newpairs,1))
                found={tuple(sorted((frame.index[i],frame.index[j]))) for i,j in zip(a,b,strict=True)}
                assert found=={(r['a'],r['b']) for r in explicit}
                for cohort,ids in [('labelled',known.index),('outside_gallery',known.index[~META.known_in_gallery.loc[known.index]])]:
                    obs={k for k in ids}
                    selected=[r for r in explicit if r['a'] in obs and r['b'] in obs]
                    tag=dict(family=family,panel=panel,stage=stage,rule=rule,cohort=cohort)
                    row=dict(**tag,photos=len(base),known=len(ids),anchors=len(clean),ambiguous=len(ambiguous),
                         conflicts=conflict_count,splits=count[rule],removed=len(explicit),known_removed=len(selected),
                         correct=sum(r['correct'] for r in selected))
                    if len(ids):
                        start=adjusted_rand_score(labels.loc[ids],base.loc[ids]);end=adjusted_rand_score(labels.loc[ids],result.loc[ids])
                        row.update(before=start,after=end,delta=end-start)
                    observations.append(row)
                if family=='187':
                    photo_outputs.append(pd.DataFrame(dict(panel=panel,stage=stage,rule=rule,before=base,after=result)).reset_index())
            # Catalogue the fully anchored pairs for a prospective alternate 196 anchor source.
            if panel=='test':
                for q in clean:
                    comparisons.append(dict(stage=stage,photo=q,group=base.at[q],physical_name=clean[q],gallery='|'.join(map(str,sorted(raw_refs[q])))))
    def dump(records,name,columns=None):
        pd.DataFrame(records,columns=columns).to_csv(DEST/name,index=False)
    dump(observations,'evaluation.csv');dump(anchors,'anchors.csv.gz');dump(audits,'conflicting_groups.csv');dump(checks,'third_checks.csv.gz')
    dump(groups,'splits.csv');dump(differences,'removed_pairs.csv.gz');dump(comparisons,'test_names.csv')
    pd.concat(photo_outputs,ignore_index=True).to_csv(DEST/'predictions187.csv.gz',index=False)
    results=pd.DataFrame(observations)
    cuts=pd.DataFrame(differences)
    summary=[]
    result=results[results.cohort=='labelled']
    for family,selection in [('full',['holdout','new0','new1']),('mixed',[p for p in result.panel.unique() if '_uniform' in p or '_neighbours' in p]),
                             ('test',['test']),('150',result[result.family=='150'].panel.unique()),
                             ('groupheld',result[result.family=='groupheld'].panel.unique()),
                             ('enriched',result[result.family=='enriched'].panel.unique())]:
        panels_subset=result[result.panel.isin(selection)]
        for (stage,rule),records in panels_subset.groupby(['stage','rule']):
            selected=cuts[(cuts.stage==stage)&(cuts.rule==rule)&cuts.panel.isin(selection)].drop_duplicates(['a','b'])
            labelled=selected[selected.known]
            summary.append(dict(family=family,stage=stage,rule=rule,panels=len(records),affected=records.splits.gt(0).sum(),
                     relations=len(selected),known_relations=len(labelled),correct=labelled.correct.eq(True).sum(),
                     gained=(records.delta>1e-12).sum(),lost=(records.delta< -1e-12).sum(),min_delta=records.delta.min(),max_delta=records.delta.max()))
    pd.DataFrame(summary).to_csv(DEST/'summary.csv',index=False)
    print(pd.DataFrame(summary).query("rule=='verified_third'").to_string(index=False),flush=True)


if __name__=='__main__':
    run()
