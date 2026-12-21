"""Measure the fixed lynx prediction inside competition-sized multispecies panels."""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from experiments.graphs import META,OUT
from experiments.lynx_masked_miew import DEST as LYNX
from experiments.lynx_population_transfer import DEST as TRANSFER

DEST = OUT/'137_all_species_ari'


def paircount(x):
    return int(np.sum(x*(x-1)//2))


def block(y,p):
    c = contingency_matrix(y,p)
    return np.array([len(y),paircount(c.sum(1)),paircount(c.sum(0)),paircount(c)],dtype=np.int64)


def ari(counts):
    n,t,p,tp = counts
    expected = t*p/(n*(n-1)/2)
    return (tp-expected)/((t+p)/2-expected) if (t+p)/2!=expected else 1.


def lookup(path,cols,truth):
    v = pd.read_csv(path).set_index('image_id')
    identities = truth.loc[v.index]
    assert v.index.is_unique and len(identities)==len(v) and identities.notna().all()
    y = identities.to_numpy(dtype=str)
    return y,[v[c].to_numpy(dtype=str) for c in cols]


def controls():
    desc = {}
    ldir = OUT/'130_lizard_new_recaptures'
    lj = pd.read_csv(ldir/'photos.csv')
    for role in ('fresh130a','fresh130b'):
        tr = lj[lj.role.eq(role)].set_index('image_id').identity
        desc['lizard',role] = lookup(ldir/f'{role}_predictions.csv',['before','before'],tr)
    for role in ('2019_20','2021_22'):
        desc['turtle',role] = lookup(OUT/f'75_turtle_unseen_seasons/{role}_groups.csv',['base','independent'],META.identity)
    for role in ('new0','new1'):
        desc['salamander',role] = lookup(OUT/f'109_salamander_density_transfer/{role}_predictions.csv',['pattern','pattern_medium'],META.identity)
    return desc


def main():
    ctrl = controls()
    parts,rows = [],[]
    cases = {k:LYNX for k in ('mixed','unseen','familiar','holdout','extra','panel_a','panel_b')}
    cases.update({k:TRANSFER for k in ('full_capped','balanced') if (TRANSFER/f'{k}_predictions.csv').exists()})
    components = {}
    for (sp,role),(y,preds) in ctrl.items():
        for i,col in enumerate(('before','planned')):
            comps = block(y,preds[i])
            components[sp,role,col] = comps
            parts.append(dict(species=sp,role=role,method=col,photos=comps[0],truth_pairs=comps[1],pred_pairs=comps[2],correct_pairs=comps[3],ari=ari(comps)))
    for role,directory in cases.items():
        y,pp = lookup(directory/f'{role}_predictions.csv',['before','adapted'],META.identity)
        lynx = np.stack([block(y,p) for p in pp])
        for method,c in zip(['before','adapted'],lynx,strict=True):
            parts.append(dict(species='lynx',role=role,method=method,photos=c[0],truth_pairs=c[1],pred_pairs=c[2],correct_pairs=c[3],ari=ari(c)))
        for salam,turtle,lizard in itertools.product(['new0','new1'],['2019_20','2021_22'],['fresh130a','fresh130b']):
            others = [('salamander',salam),('turtle',turtle),('lizard',lizard)]
            for j,state in enumerate(('before','planned')):
                counts = [components[sp,k,state] for sp,k in others]
                vals = [ari(c+np.sum(counts,axis=0)) for c in lynx]
                if len(y)==946:
                    truth = np.concatenate([np.char.add('lynx_',y)]+[np.char.add(sp+'_',ctrl[sp,k][0]) for sp,k in others])
                    sibling = [np.char.add(sp+'_',ctrl[sp,k][1][j]) for sp,k in others]
                    np.testing.assert_allclose(vals,[adjusted_rand_score(truth,np.concatenate([np.char.add('lynx_',p),*sibling])) for p in pp],atol=1e-12)
                    assert len(truth)==2409
                macro = [np.mean([ari(c),*[ari(v) for v in counts]]) for c in lynx]
                rows.append(dict(lynx=role,salamander=salam,turtle=turtle,lizard=lizard,other_state=state,
                                 total=int(len(y)+sum(c[0] for c in counts)),joint_before=vals[0],joint_after=vals[1],delta=vals[1]-vals[0],
                                 macro_before=macro[0],macro_after=macro[1],macro_delta=macro[1]-macro[0]))
    pd.DataFrame(parts).to_csv(DEST/'pair_counts.csv',index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST/'panels.csv',index=False)
    summary = frame.groupby('lynx').agg(variants=('delta','size'),minimum=('delta','min'),median=('delta','median'),
                                       maximum=('delta','max'),positive=('delta',lambda x:int((x>0).sum())),macro_delta=('macro_delta','mean'))
    summary.to_csv(DEST/'summary.csv')
    required = summary.reindex(['mixed','full_capped'])
    (DEST/'decision.json').write_text(json.dumps(dict(completed=bool(required.notna().all().all()),
        metric='mean_species_ari',both_full_panels_positive=bool(frame.loc[frame.total.eq(2409),'macro_delta'].gt(0).all()),
        pooled_both_positive=bool(required.minimum.gt(0).all()),full_size_variants=int((frame.total==2409).sum())),indent=2)+'\n')
    print(summary.round(5).to_string(),flush=True)


if __name__=='__main__':
    main()
