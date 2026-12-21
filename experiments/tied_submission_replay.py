"""Exercise the original six steps and the live three pending outcomes separately, offline."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
import io
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib

import pandas as pd

from experiments import tied_public_scores as study
from experiments import tied_submission as job
from experiments.planned_submission import store


def historical():
    states=job.States()
    remote=pd.read_csv(study.DEST/'historical_24.csv')
    records=[]
    examples={}
    with TemporaryDirectory(dir=study.DEST) as work:
        root=Path(work)
        def file_for(state):
            name=root/('input_'+'_'.join(state)+'.csv')
            if not name.exists():
                data=states.initial.copy()
                for k,s in enumerate(state):
                    data.loc[states.ids[k]]=states.labels[k][s]
                data.to_csv(name)
                assert states.decode(name)==state
            return name
        dirs=[]
        for n in study.STEPS:
            trial=root/str(n)
            trial.mkdir()
            dirs.append((n,trial))
        cached_decode=lru_cache(None)(states.decode)
        partition_names={}
        csv_verified=set()
        with patch.object(job,'predecessors',return_value=dirs),patch.object(states,'decode',side_effect=cached_decode):
            for outcomes in product((-1,0,1),repeat=len(study.STEPS)):
                best=study.BASE
                best_ref=states.receipt['ref']
                score=Decimal(states.receipt['publicScore'])
                tried={states.fingerprint(best)}
                certificates={}
                checks=[]
                eligible={}
                for ((number,folder),outcome) in zip(dirs,outcomes,strict=True):
                    candidate=study.change(number,best)
                    ref=100+number
                    store(folder/'plan.json',dict(state='complete',parent_ref=best_ref))
                    candidate_score=score+Decimal(outcome)/1000
                    certificates[folder]=dict(ref=ref,publicScore=str(candidate_score)),file_for(candidate)
                    tried.add(states.fingerprint(candidate))
                    k=study.TAXON[number]
                    if outcome==0 and min(states.support[k,best[k],candidate[k]])>1e-12:
                        eligible[k,best[k]]=number,candidate[k]
                    if outcome>0:
                        best,best_ref,score=candidate,ref,candidate_score
                expected=list(best)
                for k,src in enumerate(best):
                    if (k,src) in eligible:
                        checks.append(eligible[k,src][0])
                        expected[k]=eligible[k,src][1]
                with patch.object(job.queue,'verified',side_effect=lambda f:certificates[f]):
                    result=job.selection(states)
                chosen,final,ops,_,receipt,parent=result
                assert best==chosen and final==tuple(expected) and set(ops)==set(checks) and int(receipt['ref'])==best_ref
                assert states.decode(parent)==best
                sig=states.fingerprint(final)
                kind='no_supported_tie' if final==best else 'already_scored' if sig in tried or remote.partition.eq(sig).any() else 'queued'
                if kind not in examples:
                    examples[kind]=(result,tried)
                if kind=='queued' and (best,final) not in csv_verified:
                    stage=root/'compose'
                    stage.mkdir(exist_ok=True)
                    with redirect_stdout(io.StringIO()):
                        name=states.build(best,final,parent,stage)
                    recreated=job.read_csv(stage/name)
                    for k,sp in enumerate(final):
                        source=job.read_csv(parent).loc[states.ids[k]] if best[k]==sp else states.labels[k][sp]
                        assert source.equals(recreated.loc[states.ids[k]])
                    assert partition_names.setdefault(name,sig)==sig
                    csv_verified.add((best,final))
                records.append(dict(outcomes=' '.join(map(str,outcomes)),best='|'.join(best),candidate='|'.join(final),
                                    steps=','.join(map(str,ops)),outcome=kind))
        assert set(examples)=={'no_supported_tie','already_scored','queued'}
        for expected,(choice,tried) in examples.items():
            dest=root/expected
            dest.mkdir()
            fake=pd.concat([remote,pd.DataFrame({'partition':list(tried),'ref':range(len(tried)),
                                                 'filename':[f'staged_{i}.csv' for i in range(len(tried))]})],ignore_index=True)
            with patch.object(job,'FOLDER',dest),patch.object(job,'selection',return_value=choice),patch.object(job,'verified_history',return_value=fake),redirect_stdout(io.StringIO()):
                assert job.decide(states)==expected
            assert (dest/'plan.json').exists()==(expected=='queued')
            if expected=='queued':
                plan=job.queue.read(dest/'plan.json')
                assert plan['daily_plan_limit']==3 and plan['sha256']==job.queue.read(dest/'manifest.json')['sha256']
                # Mimic a quota retry or a restart after a valid candidate was already prepared.
                old_record=job.queue.read(dest/'selection.json')
                attempts=[]
                def kaggle_stub(command,*args):
                    if command=='submissions':
                        return json.dumps([dict(ref=plan['parent_ref'],date='2026-12-14T16:30:00+00:00',
                                                fileName='earlier_different.csv',status='COMPLETE',publicScore='0.61034')])
                    if command=='submission-limits':
                        return 'Remaining today: 5'
                    assert command=='submit' and args[3:5]==('-m','')
                    attempts.append(args)
                    return 'offline test'
                guard=lambda folder,config:job.check_before_upload(states,folder,config)
                now=datetime(2026,12,15,10,tzinfo=timezone.utc)
                later=pd.DataFrame([dict(partition=states.fingerprint(choice[1]),ref=987654)])
                with patch.object(job.upload,'kaggle',side_effect=kaggle_stub),redirect_stdout(io.StringIO()):
                    with patch.object(job,'live_history',return_value=[dict(status='SubmissionStatus.PENDING')]):
                        assert job.upload.check(dest,now,True,guard)=='waiting_for_scoring'
                    with patch.object(job,'live_history',return_value=[]),patch.object(job,'verified_history',return_value=later):
                        assert job.upload.check(dest,now,True,guard)=='already_scored'
                        assert job.queue.read(dest/'selection.json')['existing_refs']==[987654]
                    assert not attempts and job.queue.read(dest/'plan.json')['state']=='queued'
                    store(dest/'selection.json',old_record)
                    with patch.object(job,'live_history',return_value=[]),patch.object(job,'verified_history',return_value=fake):
                        assert job.upload.check(dest,now,True,guard)=='awaiting_receipt'
                        assert job.upload.check(dest,now,True,guard)=='awaiting_receipt'
                    assert len(attempts)==1

            else:
                assert not list(dest.glob('*.csv'))
    df=pd.DataFrame(records)
    assert len(df)==3**6
    df.to_csv(study.DEST/'offline_branches.csv',index=False)
    print('Score histories:',len(df),'file transitions verified:',len(csv_verified))
    print(df.outcome.value_counts().to_string())


def live(with_giant=True):
    states=job.States()
    dirs=dict(job.predecessors())
    prefix=[75,84,107,135]
    pending=[146,172,189]+([197] if with_giant else [])
    assert list(dirs)==prefix+[146,172,189,197]
    settings=job.queue.read(job.FOLDER/'window.json')
    assert settings['previous']==[str(d.relative_to(job.OUT)) for d in dirs.values()]
    source189=job.queue.read(dirs[189]/'window.json')
    assert source189['origin']==str(dirs[107].relative_to(job.OUT))
    assert source189['previous']==[str(dirs[k].relative_to(job.OUT)) for k in (146,172)]
    assert source189['species']==job.SPECIES[1] and source189['candidate']==job.SOURCES[189]
    if with_giant:
        window197=job.queue.read(dirs[197]/'window.json')
        assert window197['origin']==str(dirs[107].relative_to(job.OUT))
        assert window197['previous']==[str(dirs[k].relative_to(job.OUT)) for k in (146,172,189)]
        assert window197['species']==job.SPECIES[2]
        assert window197['candidate']==job.SOURCES[197]+'/po_107/pigment149'
        assert window197['replace_previous_species']['replacement_candidate']==job.SOURCES[197]+'/po_146/pigment149'
        assert not states.giant_tie_supported
        states.giant_transitions.to_csv(study.DEST/'giant_197_partitions.csv',index=False)
        states.giant_evidence.to_csv(study.DEST/'giant_197_tie_evidence.csv',index=False)
    history=pd.read_csv(study.DEST/'historical_24.csv',dtype={'public_score':str})
    assert len(history)==24
    prefix_rows=[]
    for k in prefix:
        receipt,path=job.queue.verified(dirs[k])
        plan=job.queue.read(dirs[k]/'plan.json')
        assert plan['state']=='complete' and int(plan['ref'])==int(receipt['ref'])
        row=dict(ref=receipt['ref'],filename=path.name,public_score=receipt['publicScore'],
                 csv_sha256=receipt['downloaded_sha256'],partition=states.fingerprint_csv(job.read_csv(path)))
        history.loc[len(history)]=row
        prefix_rows.append(dict(step=k,parent=plan['parent_ref'],**row))
    assert history.ref.is_unique and list(history.ref.tail(4))==[59720218,59720250,59720272,59720300]
    cached=pd.read_csv(study.DEST/'verified_history.csv',dtype={'public_score':str}).set_index('ref')
    for r in history.itertuples(index=False):
        stored=cached.loc[r.ref]
        assert stored.filename==r.filename and stored.csv_sha256==r.csv_sha256 and stored.partition==r.partition
        assert Decimal(stored.public_score)==Decimal(r.public_score)
    pd.DataFrame(prefix_rows).to_csv(study.DEST/'current_prefix.csv',index=False)
    states.lynx_evidence.to_csv(study.DEST/'lynx_189_support.csv',index=False)
    assert states.lynx_evidence.delta.gt(0).all()
    # An obsolete lynx source or a failed local panel must exclude 189 as an additional tie.
    original=('season','original','density','original')
    merged=('season','small_merges','density','original')
    fur=('season','fur','density','original')
    event=(189,original,merged)
    assert states.select(fur,[event])==(fur,[])
    with patch.dict(states.support,{(1,'original','small_merges'):[.01,.01,.01,0]}):
        assert states.select(original,[event])==(original,[])
    verified107=job.queue.verified(dirs[107])
    assert states.decode(verified107[1])==original
    records=[]
    with TemporaryDirectory(dir=study.DEST) as work:
        root=Path(work)
        signs=(-2,-1,0,1) if with_giant else (-1,0,1)
        for scenario in product(signs,repeat=len(pending)):
            route=root/('_'.join(map(str,scenario)))
            route.mkdir()
            best=verified107
            scored=history.copy()
            route_dirs=[(k,dirs[k]) for k in prefix]+[(k,route/str(k)) for k in pending]
            with patch.object(job,'predecessors',return_value=route_dirs),redirect_stdout(io.StringIO()):
                assert job.selection(states) is None
                for (step,stage),sign in zip(route_dirs[-len(pending):],scenario,strict=True):
                    window=job.queue.read(dirs[step]/'window.json')
                    if sign==-2:
                        stage.mkdir()
                        statuses=('failed','window_closed','daily_plan_used')
                        store(stage/'plan.json',dict(state=statuses[(sum(scenario)+step)%len(statuses)]))
                        continue
                    plan=job.queue.prepare(stage,window,best)
                    candidate=stage/plan['filename']
                    assert job.selection(states) is None
                    score=Decimal(best[0]['publicScore'])+Decimal(sign)/1000
                    ref=100000000+step
                    receipt=dict(ref=ref,publicScore=str(score),fileName=candidate.name,status='COMPLETE',
                                 downloaded_sha256=plan['sha256'])
                    store(stage/'kaggle_result.json',receipt)
                    store(stage/'plan.json',dict(plan,state='complete',ref=ref,public_score=str(score)))
                    result=job.queue.verified(stage)
                    scored.loc[len(scored)]=dict(ref=ref,filename=candidate.name,public_score=str(score),
                                      csv_sha256=plan['sha256'],partition=states.fingerprint_csv(job.read_csv(candidate)))
                    best=job.queue.better(best,result)
                chosen,final,ops,log,receipt,parent=job.selection(states)
                mlok,zelva,rys=scenario[:3]
                giant=scenario[3] if with_giant else -2
                original_sal='density_spots' if mlok>0 else 'density'
                final_sal='density_spots' if mlok>=0 else 'density'
                wanted=('season_head' if zelva>0 else 'season','small_merges' if rys>0 else 'original',
                        job.GIANT[original_sal] if giant>0 else original_sal,'original')
                expected=('season_head' if zelva>=0 else 'season','small_merges' if rys>=0 else 'fur',
                          job.GIANT[final_sal] if giant>0 else final_sal,'original')
                assert final==expected and chosen==wanted and (receipt,parent)==best
                expected_ops=[k for k,include in [(84,rys<0),(146,mlok==0),(172,zelva==0),(189,rys==0)] if include]
                assert ops==expected_ops and len(log)==len(prefix)+len(scenario)-scenario.count(-2)
                if with_giant and giant==0:
                    # Check the alternative branch only as a control with invented positive support.
                    with patch.object(states,'giant_tie_supported',True):
                        _,hypothetical,hyp_ops,_,_,_=job.selection(states)
                    assert hypothetical==(*final[:2],job.GIANT[final[2]],final[3]) and hyp_ops==ops+[197]
                signature=states.fingerprint(final)
                existing=scored[scored.partition.eq(signature)].ref.astype(int).tolist()
                kind='no_supported_tie' if chosen==final else 'already_scored' if existing else 'queued'
                dest=route/'final'
                dest.mkdir()
                with patch.object(job,'FOLDER',dest),patch.object(job,'verified_history',return_value=scored):
                    assert job.decide(states)==kind
                selection=job.queue.read(dest/'selection.json')
                assert selection['steps']==ops and selection['parent_ref']==receipt['ref']
                assert list(dest.glob('*.csv'))==([dest/selection['filename']] if kind=='queued' else [])
                if kind=='queued':
                    config=job.queue.read(dest/'plan.json')
                    result=job.read_csv(dest/config['filename'])
                    assert states.fingerprint_csv(result)==signature
                    for i,species_ids in enumerate(states.ids):
                        assert result.loc[species_ids].equals(states.labels[i][final[i]])
                    # Check the final guard with the identical complete assignment appearing after selection.
                    late=pd.concat([scored,pd.DataFrame([dict(ref=999999999,partition=signature)])],ignore_index=True)
                    with patch.object(job,'live_history',return_value=[]),patch.object(job,'verified_history',return_value=late):
                        assert job.check_before_upload(states,dest,config)=='already_scored'
                elif kind=='already_scored':
                    assert selection['existing_refs']==existing
                duplicate_ref=None
                if with_giant and giant!=-2:
                    # A collision discovered just before the POST has no local receipt.
                    # The verified, previously scored CSV can differ even in its cluster names.
                    folder=route/'197'
                    finished=job.queue.read(folder/'plan.json')
                    receipt_path=folder/'kaggle_result.json'
                    receipt_path.unlink()
                    store(folder/'plan.json',{**finished,'state':'already_scored'})
                    duplicate_ref=199000197
                    store(folder/'duplicate.json',dict(filename=finished['filename'],refs=[duplicate_ref]))
                    local=job.read_csv(folder/finished['filename'])
                    renamed=local.map(lambda value:'other_'+value)
                    signature_old=states.fingerprint_csv(renamed)
                    assert signature_old==states.fingerprint_csv(local)
                    prior_hash=hashlib.sha256(renamed.to_csv().encode()).hexdigest()
                    assert prior_hash!=finished['sha256']
                    other=scored[scored.ref.ne(100000197)].copy()
                    with patch.object(job,'verified_history',return_value=other):
                        assert job.selection(states) is None
                    other.loc[len(other)]=dict(ref=duplicate_ref,filename='prior_names.csv',
                        partition=signature_old,csv_sha256=prior_hash,public_score=finished['public_score'])
                    with patch.object(job,'verified_history',return_value=other):
                        duplicate_result=job.selection(states)
                    d_best,d_final,d_ops,d_comparisons,d_receipt,d_path=duplicate_result
                    assert (d_best,d_final,d_ops)==(chosen,final,ops)
                    assert d_comparisons[-1]['candidate_ref']==duplicate_ref
                    assert d_comparisons[-1]['confirmed_by']=='prior_scored_partition'
                    assert d_receipt['ref']==(duplicate_ref if giant>0 else receipt['ref'])
                    assert states.decode(d_path)==chosen
                    second=route/'final_after_duplicate'
                    second.mkdir()
                    with patch.object(job,'FOLDER',second),patch.object(job,'verified_history',return_value=other):
                        assert job.decide(states)==kind
                    decision=job.queue.read(second/'selection.json')
                    assert decision['parent_ref']==d_receipt['ref'] and decision['steps']==ops
                    if kind=='queued':
                        duplicate_plan=job.queue.read(second/'plan.json')
                        assert duplicate_plan['parent_ref']==d_receipt['ref']
                        assert states.decode(second/duplicate_plan['filename'])==final
                    elif kind=='already_scored':
                        assert decision['existing_refs']==other[other.partition.eq(signature)].ref.tolist()
                records.append(dict(step146=mlok,step172=zelva,step189=rys,**({'step197':giant} if with_giant else {}),
                             best='|'.join(chosen),candidate='|'.join(final),
                             steps=','.join(map(str,ops)),outcome=kind,existing_refs=','.join(map(str,existing)),
                             confirmation=receipt['ref'],filename=selection.get('filename',''),
                             **({'late_duplicate_ref':duplicate_ref} if with_giant else {})))
    df=pd.DataFrame(records)
    assert len(df)==len(signs)**len(pending) and set(df.outcome)=={'queued','no_supported_tie','already_scored'}
    if with_giant:
        df.to_csv(study.DEST/'giant_197_all_branches.csv',index=False)
        completed=df[df[[f'step{k}' for k in pending]].ne(-2).all(axis=1)]
        assert len(completed)==81
        completed.to_csv(study.DEST/'giant_197_score_branches.csv',index=False)
        print(completed.groupby(['step197','outcome']).size().unstack(fill_value=0).to_string())
    else:
        df.to_csv(study.DEST/'current_branches.csv',index=False)
    print('Actual prefix:',len(prefix_rows),'pending score histories:',len(df))
    print(df.groupby(['step197' if with_giant else 'step189','outcome']).size().unstack(fill_value=0).to_string())
    if with_giant:
        print('Late 197 duplicates checked:',df.late_duplicate_ref.notna().sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scope',choices=['historical','prior189','live','all'],nargs='?',default='all')
    scope=parser.parse_args().scope
    if scope in ('all','historical'):
        historical()
    if scope in ('all','prior189'):
        live(with_giant=False)
    if scope in ('all','live'):
        live()
