"""Export the fixed majority edits for either verified predecessor of the salamander branch."""
import json

import pandas as pd

from experiments import salamander_component_majority as majority
from experiments import salamander_joint_ari as joint
from experiments.competition_graph import export
from experiments.conditional_submission import verified
from experiments.graphs import OUT
from experiments.pattern_clusters import audit

WITH_DENSITY = majority.DEST/'s_opakovanou_hustotou'
FILES = {'pattern63':'mloci_podle_shody_tela_a_skvrn.csv',
         'density107':'mloci_opakovana_hustota_a_shoda_tela_a_skvrn.csv'}


def main():
    _,origin = verified(OUT/'63_salamander_pattern')
    src = OUT/'107_salamander_density_repeats'
    density = src/json.loads((src/'manifest.json').read_text())['filename']
    log = []
    for base,directory,path,removed in [('pattern63',majority.DEST,origin,75),('density107',WITH_DENSITY,density,90)]:
        expected = pd.read_csv(joint.DEST/f'test_{base}.csv',dtype={'before':str,'after':str}).set_index('image_id')
        previous = pd.read_csv(path).set_index('image_id').cluster
        assert expected.before.equals(previous.loc[expected.index])
        stats = audit(expected.before.to_numpy(),expected.after.to_numpy(),None)
        assert stats['added']==11 and stats['removed']==removed
        export(origin,{joint.TAXON:expected.after},directory,filename=FILES[base])
        loaded = pd.read_csv(directory/FILES[base]).set_index('image_id').cluster
        assert loaded.loc[expected.index].equals(expected.after) and loaded.index.equals(previous.index)
        others = previous.index.difference(expected.index)
        assert loaded.loc[others].equals(previous.loc[others])
        log.append(dict(parent=base,filename=FILES[base],**stats))
    pd.DataFrame(log).to_csv(majority.DEST/'csv_checks.csv',index=False)


if __name__=='__main__':
    main()
