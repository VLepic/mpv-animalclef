"""Apply a validated species change to the strongest confirmed parent in its schedule."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import time

import pandas as pd

from experiments import planned_submission as queue
from experiments.competition_graph import export
from experiments.graphs import META, OUT


def read(path):
    return json.loads(path.read_text())


def verified(folder):
    receipt = read(folder/'kaggle_result.json')
    manifest = read(folder/'manifest.json')
    name = receipt['fileName']
    assert Path(name).name==name and manifest.get('filename',name)==name
    csv = folder/name
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    assert digest==receipt['downloaded_sha256']==manifest['sha256']
    assert receipt['status'].split('.')[-1].upper()=='COMPLETE'
    return receipt, csv


def better(origin, previous):
    if previous is not None and Decimal(previous[0]['publicScore'])>Decimal(origin[0]['publicScore']):
        return previous
    return origin


def choose(window):
    best = verified(OUT/window['origin'])
    sources = window['previous']
    if isinstance(sources,str):
        sources = [sources]
    for source in sources:
        previous = OUT/source
        # The receipt is written before the predecessor atomically commits its plan.
        if not (previous/'plan.json').exists():
            return None
        state = read(previous/'plan.json')['state']
        if state=='complete':
            best = better(best,verified(previous))
        elif state not in ('failed','window_closed','daily_plan_used'):
            return None
    return best


def prepare(folder, window, result):
    receipt, parent = result
    selected_candidate = window['candidate']
    _, original = verified(OUT/window['origin'])
    meta = META[META.split.eq('test')]
    species = window['species']
    take = meta.index[meta.dataset.eq(species)]
    orig = pd.read_csv(original).set_index('image_id').cluster
    base = pd.read_csv(parent).set_index('image_id').cluster
    assert orig.index.equals(base.index)
    if not base.loc[take].equals(orig.loc[take]):
        expected = window.get('replace_previous_species')
        if expected is None:
            raise ValueError(f'Unexpected existing change for {species}')
        folder_before = OUT/expected['candidate']
        manifest_before = read(folder_before/'manifest.json')
        source = folder_before/manifest_before['filename']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==expected['sha256']==manifest_before['sha256']
        previous = pd.read_csv(source).set_index('image_id').cluster
        assert previous.index.equals(orig.index) and base.loc[take].equals(previous.loc[take])
        selected_candidate = expected.get('replacement_candidate',selected_candidate)
    candidate_dir = OUT/selected_candidate
    manifest = read(candidate_dir/'manifest.json')
    candidate = candidate_dir/manifest['filename']
    assert hashlib.sha256(candidate.read_bytes()).hexdigest()==manifest['sha256']
    assert hashlib.sha256(original.read_bytes()).hexdigest()==manifest['base_sha256']
    change = pd.read_csv(candidate).set_index('image_id').cluster
    assert orig.index.equals(change.index)
    others = orig.index.difference(take)
    assert orig.loc[others].equals(change.loc[others]) and orig.loc[take].ne(change.loc[take]).any()
    name = manifest['filename']
    if parent!=original:
        if 'combined_filenames' in window:
            name = window['combined_filenames'][parent.name]
        else:
            name = window['combined_filename']
    export(parent,{species:change.loc[take]},folder,filename=name)
    generated = read(folder/'manifest.json')
    result_csv = pd.read_csv(folder/name).set_index('image_id').cluster
    assert result_csv.index.equals(base.index) and result_csv.loc[others].equals(base.loc[others])
    assert result_csv.loc[take].equals(change.loc[take])
    if parent==original:
        assert generated['sha256']==manifest['sha256']
    plan = {key:window[key] for key in ('not_before_utc','window_end_utc','daily_plan_limit')}
    plan.update(state='queued',parent_ref=receipt['ref'],filename=name,sha256=generated['sha256'])
    queue.store(folder/'plan.json',plan)
    return plan


def checked_export_guard(folder, plan):
    """Verify the offline replay and compare the actual partition with scored submissions."""
    from experiments import tied_submission as history

    window = read(folder/'window.json')
    expected = pd.read_csv(folder/window['checked_exports']).set_index('filename', verify_integrity=True)
    record = expected.loc[plan['filename']]
    manifest = read(folder/'manifest.json')
    csv = folder/plan['filename']
    assert hashlib.sha256(csv.read_bytes()).hexdigest()==plan['sha256']==record.sha256
    assert manifest['base_sha256']==record.parent_sha256
    _, original = verified(OUT/window['origin'])
    reference = history.read_csv(original)
    species = META.dataset.loc[reference.index]
    ids = [species.index[species.eq(name)] for name in history.SPECIES]

    class Partitions:
        def fingerprint_csv(self, labels):
            assert labels.index.is_unique and set(labels.index)==set(reference.index)
            return '|'.join(history.digest(labels.loc[idx]) for idx in ids)

    partitions = Partitions()
    fingerprint = partitions.fingerprint_csv(history.read_csv(csv))
    assert fingerprint==record.partition
    rows = history.live_history()
    terminal = {'COMPLETE','FAILED','ERROR','CANCELLED'}
    if any(row['status'].split('.')[-1].upper() not in terminal for row in rows):
        return 'waiting_for_scoring'
    scored = history.verified_history(partitions,rows)
    duplicates = scored[scored.partition.eq(fingerprint)]
    if len(duplicates):
        queue.store(folder/'duplicate.json',dict(filename=csv.name,refs=duplicates.ref.astype(int).tolist()))
        return 'already_scored'
    return None


def run(folder):
    window = read(folder/'window.json')
    with (folder/'selection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last = None
        while not (folder/'plan.json').exists():
            now = datetime.now(timezone.utc)
            if now>=queue.moment(window['window_end_utc']):
                queue.store(folder/'plan.json',dict(window,state='window_closed'))
                return
            due = now>=queue.moment(window['not_before_utc'])
            parent = choose(window) if due else None
            if parent:
                prepare(folder,window,parent)
                break
            state = 'waiting_for_previous_result' if due else 'scheduled'
            if state!=last:
                print(now.isoformat(),state,flush=True)
                last = state
            time.sleep(60)
        guard = checked_export_guard if 'checked_exports' in window else None
        queue.run(folder,watch=True,before_upload=guard)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    run(args.folder.resolve())
