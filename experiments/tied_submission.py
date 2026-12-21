"""Compose supported species updates after their scored Kaggle predecessors."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import conditional_submission as queue
from experiments import planned_submission as upload
from experiments import tied_public_scores as study
from experiments.competition_graph import export
from experiments.confirm_submission import kaggle
from experiments.graphs import META, OUT

SPECIES = ('SeaTurtleID2022','LynxID2025','SalamanderID2025','TexasHornedLizards')
ORIGIN = '63_salamander_pattern'
SOURCES = {75:'75_turtle_unseen_seasons',84:'84_lynx_full_panel',107:'107_salamander_density_repeats',
           135:'135_lynx_masked_miew',146:'146_salamander_majority',172:'172_turtle_stable_head_merges',
           189:'189_lynx_merge_ari_transfer',197:'197_salamander_anchored_large_groups'}
GIANT = {'density':'density_giant','density_spots':'density_spots_giant'}
GIANT_HASH = {107:'2d6f5e623d616c86f9c4c59bc4b4177a5b0373de59e20427a16a563ed06cbc32',
              146:'3c99eb9bd1a1022e391f18737ca242c9dab9cfc1fcfa8ca400f2e7dd5575fd22'}
LYNX_CSV = 'rysi_mala_slouceni_overena_miew_a_megadescriptorem.csv'
LYNX_SHA256 = '5eda8755bf81864c7962be38ee24028767c231d6c44e7e883d7ad043124bbbf4'
LABELS = {'season':'zelvy_vzhled_a_datum','head':'zelvy_hlavy_stejny_den',
          'season_head':'zelvy_datum_a_hlavy_stejny_den','fur':'rysi_kresba_boku','body':'rysi_maskovane_telo_lora',
          'small_merges':'rysi_mala_slouceni_miew_a_megadescriptor',
          'density':'mloci_opakovane_shlukovani','spots':'mloci_shoda_tela_a_skvrn',
          'density_spots':'mloci_shlukovani_a_shoda_skvrn',
          'density_giant':'mloci_shlukovani_a_velka_skupina_podle_kresby',
          'density_spots_giant':'mloci_shlukovani_skvrny_a_velka_skupina_podle_kresby'}
FOLDER = study.DEST/'odevzdani'
WINDOW = dict(not_before_utc='2026-12-15T09:00:00+00:00',window_end_utc='2026-12-15T15:00:00+00:00',daily_plan_limit=3)


def predecessors():
    for step, folder in SOURCES.items():
        yield step, OUT/folder if step==75 else OUT/folder/'odevzdani'


def digest(series):
    return hashlib.sha256(pd.factorize(series)[0].astype('<i4').tobytes()).hexdigest()


def read_csv(path):
    frame = pd.read_csv(path, dtype={'cluster':str})
    assert list(frame.columns)==['image_id','cluster'] and frame.image_id.is_unique and frame.cluster.notna().all()
    return frame.set_index('image_id').cluster


def lynx_evidence():
    old=OUT/'185_lynx_verified_small_merges'
    new=OUT/SOURCES[189]
    method=next(r for r in queue.read(new/'decision.json') if r['method']=='main')
    assert method['qualified'] and method['csv']==LYNX_CSV
    expected=pd.read_csv(new/'exact_ari.csv').query("method=='main'").set_index('panel')
    rows=[]
    for folder,panel,base in [(old,'mixed','original'),(old,'full_capped','original'),
                              (new,'new_a','parent63'),(new,'new_b','parent63')]:
        assignments=pd.read_csv(folder/f'{panel}_predictions.csv').set_index('image_id')
        assert len(assignments)==946 and assignments.index.is_unique
        truth=META.identity.loc[assignments.index].dropna()
        scores=[adjusted_rand_score(truth,assignments.loc[truth.index,c]) for c in (base,'main')]
        delta=scores[1]-scores[0]
        assert expected.at[panel,'n']==len(truth) and np.isclose(delta,expected.at[panel,'delta'],rtol=0,atol=1e-12)
        rows.append(dict(panel=panel,photos=len(assignments),labelled=len(truth),before=scores[0],after=scores[1],delta=delta))
    return pd.DataFrame(rows)


def giant_partitions(labels,ids,reference):
    folder=OUT/SOURCES[197]
    exports=pd.read_csv(folder/'exports.csv').query("method=='archived149'").set_index('stage')
    expected=pd.read_csv(folder/'test_partitions.csv').set_index('image_id').loc[ids]
    members=pd.read_csv(folder/'test_members.csv')
    matrix=lambda data: data.to_numpy()[:,None]==data.to_numpy()[None,:]
    deltas=[]
    additions={}
    report=[]
    for stage,state in [(107,'density'),(146,'density_spots')]:
        r=exports.loc[stage]
        path=folder/r.file
        manifest=queue.read(path.parent/'manifest.json')
        assert manifest['sha256']==r.sha256==GIANT_HASH[stage]==hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest['base_ref']==59720272 and manifest['base_sha256']==r.base_sha256
        assert manifest['base_sha256']==queue.read(OUT/SOURCES[107]/'odevzdani/manifest.json')['sha256']
        if stage==146:
            assert manifest['source146_sha256']==queue.read(OUT/SOURCES[146]/'s_opakovanou_hustotou/manifest.json')['sha256']
        data=read_csv(path)
        outside=reference.index.difference(ids)
        assert data.index.equals(reference.index) and data.loc[outside].equals(reference.loc[outside])
        before=labels[state]; after=data.loc[ids]
        assert study.equivalent(before,expected[str(stage)]) and study.equivalent(after,expected[f'{stage}_archived149'])
        a,b=matrix(before),matrix(after)
        diff=a^b
        affected=ids[diff.any(axis=0)]
        group=members.loc[members.stage==stage,'image_id']
        assert len(group)==len(affected)==52 and set(affected)==set(group)
        assert before.loc[group].nunique()==1 and int((b&~a).sum())==0 and int(diff.sum())==2*1289
        deltas.append(diff)
        additions[GIANT[state]]=after
        report.append(dict(stage=stage,changed_members=len(affected),removed=int(diff.sum()/2),added=0,
                           input_partition=digest(before),output_partition=digest(after),csv_sha256=r.sha256))
    # Exactly the same 1,289 relations disappear on both paths around the square.
    # The 146 change must also have the same endpoints and direction after 197.
    assert np.array_equal(deltas[0],deltas[1])
    a,b=matrix(labels['density']),matrix(labels['density_spots'])
    c,d=matrix(additions[GIANT['density']]),matrix(additions[GIANT['density_spots']])
    assert not np.any((a^b)&deltas[0]) and np.array_equal(a&~b,c&~d) and np.array_equal(b&~a,d&~c)
    return additions,pd.DataFrame(report)


def giant_tie_evidence():
    # A repeated mixed population may reuse both competition anchors. Count
    # genuinely documented complete natural cases and independently named pairs.
    folder=OUT/SOURCES[197]
    keys=['family','panel','stage','group','mode']
    types={k:str for k in keys}
    natural=pd.read_csv(folder/'natural_evaluation.csv',dtype=types)
    rows=natural.query("method=='archived149' and mode=='panel' and photos>=12 and known_panel>0").copy()
    inventory=pd.read_csv(folder/'natural_inventory.csv',dtype=types)
    rows=rows.merge(inventory[keys+['members']],on=keys,validate='many_to_one')
    rows['delta']=rows.ari-rows.base_ari
    rows['complete']=rows.known_group.eq(rows.photos)
    rows['anchor_names']=rows.anchors.fillna('').map(lambda s:'|'.join(sorted({x.split('=')[-1] for x in s.split()})))
    measured=rows[rows.complete&rows.known_removed.gt(0)&rows.anchor_names.str.contains(r'\|')]
    independent=[]
    for row in measured[measured.delta.gt(1e-12)].itertuples():
        ids=[int(k) for k in row.members.split()]
        names=set(META.identity.loc[ids])
        assert len(ids)==row.known_group and all(pd.notna(n) for n in names)
        independent.append(names)
    supported=(any(a.isdisjoint(b) for i,a in enumerate(independent) for b in independent[i+1:])
               and not measured.delta.lt(-1e-12).any())
    return bool(supported),rows


class States:
    def __init__(self):
        self.receipt,self.origin=queue.verified(OUT/ORIGIN)
        self.initial=read_csv(self.origin)
        species=META.dataset.loc[self.initial.index]
        self.ids=[species[species==s].index for s in SPECIES]
        assert [len(g) for g in self.ids]==[500,946,689,274]
        self.labels=[{'original':self.initial.loc[idx]} for idx in self.ids]
        choices=[(0,'season',SOURCES[75]),(0,'head',SOURCES[172]),(0,'season_head',SOURCES[172]+'/po_sezonnim_slouceni'),
                 (1,'fur',SOURCES[84]),(1,'body',SOURCES[135]),(2,'density',SOURCES[107]),(2,'spots',SOURCES[146]),
                 (2,'density_spots',SOURCES[146]+'/s_opakovanou_hustotou')]
        for slot,state,name in choices:
            folder=OUT/name
            manifest=queue.read(folder/'manifest.json')
            path=folder/manifest['filename']
            assert manifest['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            data=read_csv(path)
            assert self.initial.index.equals(data.index)
            other=self.initial.index.difference(self.ids[slot])
            assert self.initial.loc[other].equals(data.loc[other])
            self.labels[slot][state]=data.loc[self.ids[slot]]
        panels=[study.cases(i) for i in range(2)]
        self.support={}
        for slot in range(4):
            for src,dst in product(self.labels[slot],repeat=2):
                self.support[slot,src,dst]=[p[slot].full[dst]-p[slot].full[src] for p in panels]
        receipt,parent=queue.verified(OUT/SOURCES[107]/'odevzdani')
        assert int(receipt['ref'])==59720272
        base=read_csv(parent)
        source=OUT/SOURCES[189]/LYNX_CSV
        manifest=queue.read(source.parent/'manifest.json')
        assert manifest['filename']==LYNX_CSV and manifest['parent_ref']==receipt['ref']
        assert manifest['base_sha256']==receipt['downloaded_sha256']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['sha256']==LYNX_SHA256
        candidate=read_csv(source)
        lynx=self.ids[1]
        other=self.initial.index.difference(lynx)
        assert candidate.index.equals(base.index) and candidate.loc[other].equals(base.loc[other])
        proof=pd.read_csv(OUT/'185_lynx_verified_small_merges/test_predictions.csv').set_index('image_id')
        assert len(proof)==946 and set(proof.index)==set(lynx)
        assert study.equivalent(base.loc[lynx],self.labels[1]['original'])
        assert study.equivalent(base.loc[lynx],proof.original) and study.equivalent(candidate.loc[lynx],proof.main)
        self.labels[1]['small_merges']=candidate.loc[lynx]
        self.lynx_evidence=lynx_evidence()
        self.support[1,'original','small_merges']=self.lynx_evidence.delta.tolist()
        additions,self.giant_transitions=giant_partitions(self.labels[2],self.ids[2],base)
        self.labels[2].update(additions)
        self.giant_tie_supported,self.giant_evidence=giant_tie_evidence()
        self.fingerprints=[{k:digest(x) for k,x in g.items()} for g in self.labels]
        for g in self.fingerprints:
            assert len(g)==len(set(g.values()))

    def fingerprint(self, state):
        return '|'.join(self.fingerprints[k][name] for k,name in enumerate(state))

    def fingerprint_csv(self, data):
        assert len(data)==len(self.initial) and set(data.index)==set(self.initial.index)
        return '|'.join(digest(data.loc[idx]) for idx in self.ids)

    def decode(self, path):
        keys=self.fingerprint_csv(read_csv(path)).split('|')
        return tuple(next(n for n,v in self.fingerprints[k].items() if v==key) for k,key in enumerate(keys))

    def select(self, best, tied):
        historical=[event for event in tied if event[0] in study.STEPS]
        standard={v:k for k,v in GIANT.items()}.get(best[2],best[2])
        projected=(best[0],best[1],standard,best[3])
        final,steps=study.compose_ties(projected,historical,lambda k,s,c:min(self.support[k,s,c])>1e-12,
                                  lambda k,c:self.fingerprints[k][c])
        for number,source,target in tied:
            if number==189 and source[1]==best[1] and min(self.support.get((1,source[1],target[1]),[0]))>1e-12:
                # The latest compatible tie takes precedence over an earlier lynx tie.
                final=(*final[:1],target[1],*final[2:])
                steps=[step for step in steps if study.TAXON[step]!=1]+[189]
        keep_giant=best[2] in GIANT.values()
        for number,source,target in tied:
            if number==197 and self.giant_tie_supported and source[2]==standard and target[2]==GIANT.get(standard):
                keep_giant=True
                steps.append(197)
        if keep_giant:
            final=(*final[:2],GIANT[final[2]],final[3])
        return final,steps

    def build(self, best, final, parent, folder):
        assert self.decode(parent)==best and final!=best
        changes={SPECIES[k]:self.labels[k][target] for k,target in enumerate(final) if target!=best[k]}
        name='_'.join(LABELS[s] for s in final if s!='original')+'.csv'
        export(parent,changes,folder,filename=name)
        assert self.decode(folder/name)==final
        return name


def live_history():
    return json.loads(kaggle('submissions',upload.COMP,'--page-size','200','--format','json'))


def verified_history(states,rows=None):
    if rows is None:
        rows=live_history()
    assert len(rows)<200
    complete={int(row['ref']):row for row in rows if row['status'].split('.')[-1].upper()=='COMPLETE'}
    path=study.DEST/'verified_history.csv'
    cache=pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['ref','filename','public_score','csv_sha256','partition'])
    known={int(r.ref):r for r in cache.itertuples(index=False)}
    paths={}
    wanted=set(complete)-set(known)
    if wanted:
        for record_path in OUT.parent.rglob('kaggle_result*.json'):
            record=queue.read(record_path)
            ref=record.get('ref',record.get('submission_id'))
            if ref is None or int(ref) not in wanted:
                continue
            ref=int(ref)
            file=record_path.parent/complete[ref]['fileName']
            expected=record.get('downloaded_sha256') or record.get('submission_sha256')
            if file.is_file() and expected and hashlib.sha256(file.read_bytes()).hexdigest()==expected:
                paths[ref]=file
    records=[]
    for ref,remote in complete.items():
        if ref in known:
            r=known[ref]
            assert r.filename==remote['fileName'] and Decimal(str(r.public_score))==Decimal(remote['publicScore'])
            records.append(r._asdict())
            continue
        with TemporaryDirectory() as work:
            folder=Path(work)
            if ref in paths:
                file=paths[ref]
            else:
                kaggle('submission-download',ref,'-p',folder,'-q')
                files=[p for p in folder.rglob('*') if p.is_file()]
                assert len(files)==1
                file=files[0]
            records.append(dict(ref=ref,filename=remote['fileName'],public_score=remote['publicScore'],
                                csv_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                partition=states.fingerprint_csv(read_csv(file))))
    result=pd.DataFrame(records)
    tmp=path.with_suffix('.tmp')
    result.to_csv(tmp,index=False)
    tmp.replace(path)
    return result


def scored_duplicate(states,folder,plan):
    duplicate=queue.read(folder/'duplicate.json')
    manifest=queue.read(folder/'manifest.json')
    name=plan['filename']
    assert Path(name).name==name and duplicate['filename']==manifest['filename']==name
    candidate=folder/name
    assert hashlib.sha256(candidate.read_bytes()).hexdigest()==plan['sha256']==manifest['sha256']
    refs={int(ref) for ref in duplicate['refs']}
    assert refs
    history=verified_history(states)
    seen=history[history.ref.isin(refs)]
    if set(seen.ref)!=refs:
        return None
    assert seen.partition.eq(states.fingerprint_csv(read_csv(candidate))).all()
    # The confirmed file can have different cluster names. Its reference and
    # score are real; the prepared local CSV is its equivalent partition.
    best=max(seen.itertuples(),key=lambda row:(Decimal(str(row.public_score)),-int(row.ref)))
    return {'ref':int(best.ref),'publicScore':str(best.public_score)},candidate


def selection(states):
    best=study.BASE
    receipt,parent=states.receipt,states.origin
    tied=[]
    comparisons=[]
    for step,folder in predecessors():
        planfile=folder/'plan.json'
        if not planfile.exists():
            return None
        plan=queue.read(planfile)
        if plan['state'] in ('failed','window_closed','daily_plan_used'):
            continue
        if step==197 and plan['state']=='already_scored':
            verified=scored_duplicate(states,folder,plan)
            if verified is None:
                return None
            candidate,file=verified
        elif plan['state']=='complete':
            candidate,file=queue.verified(folder)
        else:
            return None
        assert int(plan['parent_ref'])==int(receipt['ref'])
        if step==189:
            assert best[1]=='original'
            next_state=(best[0],'small_merges',*best[2:])
        elif step==197:
            next_state=(*best[:2],GIANT[best[2]],best[3])
        else:
            next_state=study.change(step,best)
        assert states.decode(file)==next_state
        diff=Decimal(candidate['publicScore'])-Decimal(receipt['publicScore'])
        comparisons.append(dict(step=step,parent_ref=receipt['ref'],candidate_ref=candidate['ref'],delta=str(diff),
                                confirmed_by='prior_scored_partition' if plan['state']=='already_scored' else 'scored_upload'))
        if diff>0:
            best,receipt,parent=next_state,candidate,file
        elif diff==0:
            tied.append((step,best,next_state))
    final,ops=states.select(best,tied)
    return best,final,ops,comparisons,receipt,parent


def decide(states):
    choice=selection(states)
    if choice is None:
        return 'waiting_for_results'
    best,final,ops,comparisons,receipt,parent=choice
    record=dict(parent_ref=receipt['ref'],best=best,candidate=final,steps=ops,comparisons=comparisons)
    if final==best:
        upload.store(FOLDER/'selection.json',dict(record,outcome='no_supported_tie'))
        return 'no_supported_tie'
    history=verified_history(states)
    matches=history[history.partition.eq(states.fingerprint(final))]
    if len(matches):
        upload.store(FOLDER/'selection.json',dict(record,outcome='already_scored',existing_refs=matches.ref.astype(int).tolist()))
        return 'already_scored'
    name=states.build(best,final,parent,FOLDER)
    assert not history.filename.eq(name).any()
    manifest=queue.read(FOLDER/'manifest.json')
    upload.store(FOLDER/'selection.json',dict(record,outcome='candidate',filename=name))
    upload.store(FOLDER/'plan.json',dict(WINDOW,state='queued',parent_ref=receipt['ref'],filename=name,sha256=manifest['sha256']))
    return 'queued'


def check_before_upload(states,folder,plan):
    rows=live_history()
    pending=[r for r in rows if r['status'].split('.')[-1].upper() not in ('COMPLETE','FAILED','ERROR','CANCELLED')]
    if pending:
        return 'waiting_for_scoring'
    history=verified_history(states,rows)
    record=queue.read(folder/'selection.json')
    signature=states.fingerprint(tuple(record['candidate']))
    assert states.fingerprint_csv(read_csv(folder/plan['filename']))==signature
    same=history[history.partition.eq(signature)]
    if not same.empty:
        upload.store(folder/'selection.json',dict(record,outcome='already_scored',existing_refs=same.ref.astype(int).tolist()))
        return 'already_scored'
    return None


def watch():
    settings=queue.read(FOLDER/'window.json')
    assert all(settings[k]==v for k,v in WINDOW.items())
    with (FOLDER/'selection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None
        states=None
        while not (FOLDER/'plan.json').exists():
            now=datetime.now(timezone.utc)
            if now>=upload.moment(WINDOW['window_end_utc']):
                upload.store(FOLDER/'plan.json',dict(WINDOW,state='window_closed'))
                return
            if now<upload.moment(WINDOW['not_before_utc']):
                status='scheduled'
            else:
                try:
                    if states is None:
                        states=States()
                    status=decide(states)
                except (subprocess.SubprocessError,OSError) as exc:
                    status=f'retry_{type(exc).__name__}'
            if last!=status:
                print(now.isoformat(),status,flush=True)
                last=status
            if status in ('already_scored','no_supported_tie'):
                upload.store(FOLDER/'plan.json',dict(WINDOW,state=status))
                return
            if status=='queued':
                break
            time.sleep(60)
        if states is None:
            states=States()
        upload.run(FOLDER,watch=True,before_upload=lambda folder,plan:check_before_upload(states,folder,plan))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('action',choices=['history','watch'])
    if args.parse_args().action=='history':
        print('verified',len(verified_history(States())),flush=True)
    else:
        watch()
