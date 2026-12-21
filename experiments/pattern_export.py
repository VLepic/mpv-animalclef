"""Export the small dorsal-group correction on the verified image-based parent."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.pattern_clusters import DEST, audit

PARENT = OUT/'60_species_lora/autonomous.csv'


def main():
    assert sha256(PARENT.read_bytes()).hexdigest() == '271915c9ac9fcc1f066df13ebc506b52dfece1b13c58e87cd4ccc262acf0fe2a'
    measures = []
    for role in ('eval','test'):
        frame = pd.read_csv(DEST/f'{role}_pattern.csv',dtype={'base':str,'split':str}).set_index('image_id')
        view = META.loc[frame.index].orientation
        top = view.eq('top').groupby(frame.base).transform('all')
        size = frame.groupby('base').base.transform('size')
        result = frame.base.where(~(top & size.between(2,4)), frame.split)
        # Cluster names have no semantic meaning. Reuse the parent name for one piece.
        for label, group in frame.groupby('base'):
            parts = result.loc[group.index]
            if parts.nunique()>1:
                largest = parts.value_counts().index[0]
                result.loc[group.index[parts==largest]] = label
        y = META.loc[frame.index].identity.to_numpy() if role=='eval' else None
        measures.append({'role':role, **audit(frame.base.to_numpy(),result.to_numpy(),y)})
        pair = pd.DataFrame({'before':frame.base,'after':result})
        assert pair.groupby('after').before.nunique().max() == 1
        pair.to_csv(DEST/f'{role}_selected.csv')
        if role=='test':
            parent = pd.read_csv(PARENT).set_index('image_id').cluster
            assert np.array_equal(parent.loc[frame.index],frame.base)
            receipt = DEST/'kaggle_result.json'
            filename = json.loads(receipt.read_text())['fileName'] if receipt.exists() else 'mloci_deleni_podle_kresby.csv'
            export(PARENT,{'SalamanderID2025':result},DEST,filename=filename)
    stats = pd.DataFrame(measures)
    stats.to_csv(DEST/'selected_metrics.csv',index=False)
    print(stats.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
