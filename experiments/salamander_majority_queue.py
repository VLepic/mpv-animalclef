"""Verify every known parent composition and publish the window only after mixed-panel validation."""
import contextlib
import io
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments import conditional_submission as queue
from experiments import salamander_component_majority as majority
from experiments import salamander_joint_ari as joint
from experiments.graphs import META,OUT
from experiments.planned_submission import store
from experiments.salamander_majority_csv import FILES,WITH_DENSITY
from experiments.salamander_mixed_parents import DEST as MIXED

TURTLE = '75_turtle_unseen_seasons'
LYNX = '84_lynx_full_panel'
DENSITY = '107_salamander_density_repeats'
ADAPTER = '135_lynx_masked_miew'
ORIGIN = '63_salamander_pattern'


def source(folder):
    meta = queue.read(OUT/folder/'manifest.json')
    return meta['filename'],pd.read_csv(OUT/folder/meta['filename']).set_index('image_id').cluster


def build(activate=False):
    receipt,origin = queue.verified(OUT/ORIGIN)
    initial = pd.read_csv(origin).set_index('image_id').cluster
    datasets = META.dataset.loc[initial.index]
    variants = {k:source(k) for k in (TURTLE,LYNX,DENSITY,ADAPTER)}
    lynx_names = queue.read(OUT/LYNX/'odevzdani/window.json')
    salam_names = queue.read(OUT/DENSITY/'odevzdani/window.json')
    adapted_names = queue.read(OUT/ADAPTER/'odevzdani/window.json')
    prev = [TURTLE,*[f'{k}/odevzdani' for k in (LYNX,DENSITY,ADAPTER)]]
    window = dict(not_before_utc='2026-12-14T08:00:00+00:00',window_end_utc='2026-12-14T15:00:00+00:00',
                  daily_plan_limit=3,origin=ORIGIN,previous=prev,candidate=majority.DEST.name,species=joint.TAXON,
                  replace_previous_species={'candidate':DENSITY,'sha256':queue.read(OUT/DENSITY/'manifest.json')['sha256'],
                                            'replacement_candidate':str(WITH_DENSITY.relative_to(OUT))},combined_filenames={})
    records = []
    with TemporaryDirectory(dir=OUT) as work:
        scratch = Path(work)
        stage = scratch/'compose'
        stage.mkdir()
        for turtle,lynx,salam in itertools.product((False,True),('original','fur','adapted'),(False,True)):
            parent = initial.copy()
            name = origin.name
            if turtle:
                name,labels = variants[TURTLE]
                take = datasets.eq('SeaTurtleID2022')
                parent.loc[take] = labels.loc[take]
            if lynx=='fur':
                name = lynx_names['combined_filename'] if turtle else variants[LYNX][0]
                take = datasets.eq('LynxID2025')
                parent.loc[take] = variants[LYNX][1].loc[take]
            if salam:
                name = salam_names['combined_filenames'][name] if name!=origin.name else variants[DENSITY][0]
                take = datasets.eq(joint.TAXON)
                parent.loc[take] = variants[DENSITY][1].loc[take]
            if lynx=='adapted':
                name = adapted_names['combined_filenames'][name] if name!=origin.name else variants[ADAPTER][0]
                take = datasets.eq('LynxID2025')
                parent.loc[take] = variants[ADAPTER][1].loc[take]
            kind = 'density107' if salam else 'pattern63'
            expected = pd.read_csv(joint.DEST/f'test_{kind}.csv').set_index('image_id')
            assert parent.loc[expected.index].equals(expected.before)
            filename = FILES[kind]
            prefix = (['zelvy_podle_data'] if turtle else []) + {'original':[], 'fur':['rysi_podle_srsti'],
                                                                 'adapted':['rysi_podle_maskovaneho_tela_lora']}[lynx]
            if prefix:
                filename = '_'.join([*prefix,filename])
            path = origin if name==origin.name else scratch/name
            if path!=origin:
                window['combined_filenames'][name] = filename
                parent.rename('cluster').to_csv(path)
            with contextlib.redirect_stdout(io.StringIO()):
                plan = queue.prepare(stage,window,(receipt,path))
            after = pd.read_csv(stage/plan['filename']).set_index('image_id').cluster
            assert plan['filename']==filename and after.index.equals(initial.index)
            take = datasets.eq(joint.TAXON)
            assert after[~take].equals(parent[~take]) and after.loc[expected.index].equals(expected.after)
            records.append(dict(turtle=turtle,lynx=lynx,salamander=kind,parent=name,filename=filename,sha256=plan['sha256']))
        invalid = initial.copy()
        q = datasets[datasets.eq(joint.TAXON)].index[0]
        invalid.at[q] = 'cluster_SalamanderID2025_unrelated'
        path = scratch/'invalid_parent.csv'
        invalid.to_csv(path)
        try:
            queue.prepare(stage,window,(receipt,path))
        except AssertionError:
            pass
        else:
            raise AssertionError('An unexpected salamander parent was accepted')
    table = pd.DataFrame(records)
    assert len(table)==table.sha256.nunique()==table.filename.nunique()==12
    directory = majority.DEST/'odevzdani'
    directory.mkdir(exist_ok=True)
    table.to_csv(directory/'offline_checks.csv',index=False)
    if activate:
        assert queue.read(majority.DEST/'decision.json')['passes_existing_panels']
        assert queue.read(joint.DEST/'decision.json')['all_positive']
        assert queue.read(MIXED/'decision.json')['eligible_for_queue']
        store(directory/'window.json',window)
    print('Verified',len(records),'predecessor compositions. Window activated:',activate,flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--activate',action='store_true')
    build(parser.parse_args().activate)
