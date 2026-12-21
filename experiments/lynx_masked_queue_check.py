"""Offline cross-check of all previous turtle, lynx and salamander outcomes."""
from contextlib import redirect_stdout
import io
import itertools
from pathlib import Path
import tempfile

import pandas as pd

from experiments.conditional_submission import prepare,read,verified
from experiments.graphs import META,OUT
from experiments.lynx_masked_miew import DEST


def main():
    folder = DEST/'odevzdani'
    window = read(folder/'window.json')
    assert read(OUT/'136_lynx_population_transfer/decision.json')['queue_candidate']
    assert read(OUT/'137_all_species_ari/decision.json')['both_full_panels_positive']
    receipt,origin = verified(OUT/window['origin'])
    initial = pd.read_csv(origin).set_index('image_id').cluster
    target = META.dataset.loc[initial.index]
    variants = {}
    for kind,experiment in [('turtle','75_turtle_unseen_seasons'),('lynx','84_lynx_full_panel'),('salamander','107_salamander_density_repeats')]:
        f = OUT/experiment
        name = read(f/'manifest.json')['filename']
        variants[kind] = (name,pd.read_csv(f/name).set_index('image_id').cluster)
    both = read(OUT/'84_lynx_full_panel/odevzdani/window.json')['combined_filename']
    plus = read(OUT/'107_salamander_density_repeats/odevzdani/window.json')['combined_filenames']
    adapted = pd.read_csv(DEST/read(DEST/'manifest.json')['filename']).set_index('image_id').cluster
    check = []
    with tempfile.TemporaryDirectory(dir=OUT) as root:
        work = Path(root)
        for turtle,lynx,salam in itertools.product([False,True],repeat=3):
            base = initial.copy()
            name = origin.name
            for use,k,sp in [(turtle,'turtle','SeaTurtleID2022'),(lynx,'lynx','LynxID2025'),(salam,'salamander','SalamanderID2025')]:
                if use:
                    before_name = name
                    name,pred = variants[k]
                    base.loc[target==sp] = pred.loc[target==sp]
                    if k=='lynx' and turtle:
                        name = both
                    if k=='salamander' and (turtle or lynx):
                        name = plus[before_name]
            parent = origin
            if turtle or lynx or salam:
                parent = work/name
                base.to_csv(parent)
            stage = work/'staging'
            stage.mkdir(exist_ok=True)
            with redirect_stdout(io.StringIO()):
                plan = prepare(stage,window,(receipt,parent))
            result = pd.read_csv(stage/plan['filename']).set_index('image_id').cluster
            assert result[target!='LynxID2025'].equals(base[target!='LynxID2025'])
            assert result[target=='LynxID2025'].equals(adapted[target=='LynxID2025'])
            check.append(dict(turtle=turtle,lynx84=lynx,salamander=salam,filename=plan['filename'],sha256=plan['sha256']))
        corrupt = initial.copy()
        idx = target[target.eq('LynxID2025')].index[0]
        corrupt.loc[idx] = 'cluster_LynxID2025_unrelated'
        invalid = work/'unrelated.csv'
        corrupt.to_csv(invalid)
        try:
            prepare(stage,window,(receipt,invalid))
        except AssertionError:
            pass
        else:
            raise AssertionError('Unexpected lynx variant accepted')
    pd.DataFrame(check).to_csv(folder/'offline_checks.csv',index=False)
    assert len(set(r['sha256'] for r in check))==4
    print('All eight predecessor compositions verified')


if __name__=='__main__':
    main()
