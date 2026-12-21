"""Read-only submission checks and offline replay of archived experiments."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from experiments.confirm_submission import confirm, kaggle
from experiments.confirm_submission import kaggle as _read_only_cli

COMP='animal-clef-26-zcu-fav'


def moment(s):
    value=datetime.fromisoformat(s)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def store(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def check(folder,now,upload,before_upload=None):
    plan_path=folder/'plan.json'
    plan=json.loads(plan_path.read_text())
    state=plan['state']
    if state not in ('queued','awaiting_receipt'):
        return state
    manifest=json.loads((folder/'manifest.json').read_text())
    filename=plan['filename']
    assert filename==Path(filename).name==manifest['filename'] and filename.endswith('.csv')
    if Path(filename).stem.casefold() == 'autonomous':
        raise ValueError('Name the submission CSV after the experiment before queueing it.')
    path=folder/filename
    assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['sha256']==manifest['sha256']
    if now<moment(plan['not_before_utc']):
        return 'scheduled'
    entries=json.loads(kaggle('submissions',COMP,'--format','json'))
    matches=[r for r in entries if r['fileName']==filename]
    if matches:
        assert len(matches)==1
        entry=matches[0]
        status=entry['status'].split('.')[-1].upper()
        if status=='COMPLETE':
            if upload:
                confirm(folder,entry['ref'])
                receipt=json.loads((folder/'kaggle_result.json').read_text())
                assert not receipt.get('description')
                plan.update(state='complete',ref=entry['ref'],public_score=entry.get('publicScore'))
                store(plan_path,plan)
            return 'complete'
        if status in ('ERROR','FAILED','CANCELLED'):
            if upload:
                plan.update(state='failed',ref=entry['ref'],remote_status=status)
                store(plan_path,plan)
            return 'failed'
        return 'awaiting_receipt'
    if state=='awaiting_receipt':
        return 'review_upload' if now>=moment(plan['window_end_utc']) else state
    if now>=moment(plan['window_end_utc']):return 'window_closed'
    parent=next(r for r in entries if r['ref']==plan['parent_ref'])
    if any(moment(r['date'])>moment(parent['date']) and r.get('publicScore')
           and Decimal(r['publicScore'])>Decimal(parent['publicScore']) for r in entries):
        return 'review_parent'
    count_today=sum(moment(r['date']).date()==now.date() for r in entries)
    if count_today>=plan['daily_plan_limit']:return 'daily_plan_used'
    limits=kaggle('submission-limits',COMP)
    if not int(re.search(r'Remaining today:\s*(\d+)',limits)[1]):return 'quota_exhausted'
    if not upload or kaggle is _read_only_cli:return 'ready'
    if before_upload is not None:
        status=before_upload(folder,plan)
        if status:
            return status
    # Persist before the POST. On an ambiguous network result subsequent checks
    # search the server history before any further quota can be used.
    plan.update(state='awaiting_receipt',attempt_time_utc=now.isoformat())
    store(plan_path,plan)
    print(kaggle('submit',COMP,'-f',path,'-m','','-q'),flush=True)
    return 'awaiting_receipt'


def run(folder,watch,before_upload=None):
    if not watch or kaggle is _read_only_cli:
        print(check(folder,datetime.now(timezone.utc),False),flush=True)
        return
    with (folder/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None
        while True:
            now=datetime.now(timezone.utc)
            try:
                status=check(folder,now,True,before_upload)
            except (subprocess.SubprocessError,OSError) as exc:
                status=f'retry_{type(exc).__name__}'
            if status!=last:print(now.isoformat(),status,flush=True)
            last=status
            if status in ('scheduled','awaiting_receipt','quota_exhausted','waiting_for_scoring') or status.startswith('retry_'):
                time.sleep(45 if status=='awaiting_receipt' else 60)
                continue
            if status in ('review_parent','window_closed','daily_plan_used','review_upload','already_scored'):
                plan=json.loads((folder/'plan.json').read_text())
                plan['state']=status
                store(folder/'plan.json',plan)
            return


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    run(args.folder.resolve(),args.watch)
