"""Export the same-day head rule and replay every reachable submission before scheduling it."""
from contextlib import redirect_stdout
from itertools import product
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import conditional_submission as queue
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.planned_submission import store
from experiments.turtle_stable_head_merges import DEST

ORIGIN = '63_salamander_pattern'
TURTLE = '75_turtle_unseen_seasons'
TAXON = 'SeaTurtleID2022'
STEPS = ['84_lynx_full_panel', '107_salamander_density_repeats',
         '135_lynx_masked_miew', '146_salamander_majority']
BASE_NAME = 'zelvy_hlavy_a_tela_ze_stejneho_dne'


def filename(season, lynx, salamander):
    parts = [BASE_NAME]
    if season:
        parts.append('po_sezonnim_slouceni')
    if lynx:
        parts.append({'fur': 'rysi_kresba_boku', 'body': 'rysi_maskovane_telo'}[lynx])
    if salamander:
        parts.append({'density': 'mloci_opakovane_shlukovani', 'spots': 'mloci_shoda_tela_a_skvrn',
                      'both': 'mloci_shlukovani_a_shoda_skvrn'}[salamander])
    return '_'.join(parts) + '.csv'


def parents(work, receipt, origin):
    first = queue.read(OUT/TURTLE/'manifest.json')
    states = {(False, '', ''): origin, (True, '', ''): OUT/TURTLE/first['filename']}
    for step in STEPS:
        window = queue.read(OUT/step/'odevzdani/window.json')
        for (season, lynx, salamander), parent in list(states.items()):
            if step == STEPS[0]:
                key = season, 'fur', salamander
            elif step == STEPS[1]:
                key = season, lynx, 'density'
            elif step == STEPS[2]:
                key = season, 'body', salamander
            else:
                key = season, lynx, 'both' if salamander == 'density' else 'spots'
            folder = work/step/parent.stem
            folder.mkdir(parents=True)
            plan = queue.prepare(folder, window, (receipt, parent))
            candidate = folder/plan['filename']
            if key in states:
                prior = states[key]
                assert prior.name == candidate.name and prior.read_bytes() == candidate.read_bytes()
            states[key] = candidate
    assert set(states) == set(product([False, True], ['', 'fur', 'body'], ['', 'density', 'spots', 'both']))
    return states


def main():
    report = pd.read_csv(DEST/'summary.csv').query("method == 'fixed_one_day'").set_index('stage')
    assert report.qualified_for_size_review.all() and len(report) == 2
    sparse = pd.read_csv(OUT/'170_turtle_same_day_consensus/analogues.csv')
    support = sparse.query("stage=='after_season' and method=='directed_one_day' and cohort=='sparse'")
    receipt, origin = queue.verified(OUT/ORIGIN)
    season_manifest = queue.read(OUT/TURTLE/'manifest.json')
    seasonal = OUT/TURTLE/season_manifest['filename']
    candidate = {}
    truths = META.dataset[META.split.eq('test')]
    folder = DEST/'odevzdani'
    folder.mkdir(exist_ok=True)
    for season, stage, base in [(False, 'before_season', origin), (True, 'after_season', seasonal)]:
        table = pd.read_csv(DEST/f'test_{stage}_predictions.csv').set_index('image_id')
        table = table.sort_index()
        current = pd.read_csv(base).set_index('image_id').cluster.loc[table.index]
        assert current.equals(table.before)
        compact = pd.read_csv(OUT/'170_turtle_same_day_consensus'/f'test_{stage}_predictions.csv').set_index('image_id')
        ix, jx = np.triu_indices(len(table), 1)
        def pairs(labels):
            x = labels.to_numpy()
            return x[ix] == x[jx]
        before, after = pairs(current), pairs(table.fixed_one_day)
        assert np.array_equal(after, pairs(compact.directed_one_day.loc[table.index]))
        assert not (before & ~after).any() and int((after & ~before).sum()) == report.at[stage, 'test_pairs']
        date = META.date.loc[table.index].to_numpy()
        assert (date[ix[after & ~before]] == date[jx[after & ~before]]).all()
        shapes = pd.read_csv(DEST/'analogues.csv').query("stage==@stage and method=='fixed_one_day'")[['small','large']]
        sizes = shapes.merge(support, on=['small','large'], validate='one_to_one')
        assert len(sizes) == len(shapes) and (sizes.correct / sizes.known >= .95).all()
        candidate[season] = table.fixed_one_day
        export(origin, {TAXON: table.fixed_one_day}, DEST/'po_sezonnim_slouceni' if season else DEST,
               filename=filename(season, '', ''))
    previous = [TURTLE, *[s+'/odevzdani' for s in STEPS]]
    window = dict(not_before_utc='2026-12-14T16:00:00+00:00', window_end_utc='2026-12-15T00:00:00+00:00',
                  daily_plan_limit=3, origin=ORIGIN, previous=previous, species=TAXON, candidate=DEST.name,
                  replace_previous_species=dict(candidate=TURTLE, sha256=season_manifest['sha256'],
                                                replacement_candidate=DEST.name+'/po_sezonnim_slouceni'),
                  combined_filenames={})
    records = []
    with TemporaryDirectory(dir=OUT) as scratch, redirect_stdout(io.StringIO()):
        work = Path(scratch)
        test_folder = work/'replay'
        test_folder.mkdir()
        for (season, lynx, salamander), parent in parents(work, receipt, origin).items():
            if parent != origin:
                window['combined_filenames'][parent.name] = filename(season, lynx, salamander)
            plan = queue.prepare(test_folder, window, (receipt, parent))
            output = pd.read_csv(test_folder/plan['filename']).set_index('image_id').cluster
            other = truths.loc[output.index].ne(TAXON)
            original = pd.read_csv(parent).set_index('image_id').cluster
            assert output.loc[other].equals(original.loc[other])
            assert output.loc[candidate[season].index].equals(candidate[season])
            assert plan['filename'] == filename(season, lynx, salamander)
            records.append(dict(season=season, lynx=lynx, salamander=salamander, parent=parent.name,
                                filename=plan['filename'], sha256=plan['sha256']))
    checks = pd.DataFrame(records)
    assert checks.sha256.nunique() == checks.filename.nunique() == len(checks) == 24
    checks.to_csv(folder/'offline_checks.csv', index=False)
    store(folder/'window.json', window)
    print('Verified all 24 predecessor compositions.')


if __name__ == '__main__':
    main()
