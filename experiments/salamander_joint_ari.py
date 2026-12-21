"""Measure incremental salamander edits on both potential parents in multi-species ARI."""
import itertools
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_combined_ari as joint
from experiments import salamander_component_majority as majority
from experiments import salamander_component_selection as study
from experiments.graphs import META,OUT
from experiments.salamander_full_parent import DEST as FULL,disagreements

DEST = OUT/'148_salamander_joint_ari'
TAXON = 'SalamanderID2025'


def proposals(prior, target, base):
    assert prior.index.equals(target.index) and prior.index.equals(base.index)
    frame = pd.DataFrame({'before':prior,'adapted':target})
    _,members = study.changed(frame)
    a,b = prior.to_numpy(),base.to_numpy()
    protected = set(base.index[((a[:,None]==a)!=(b[:,None]==b)).any(axis=1)])
    out = base.astype(str).copy()
    accepted = []
    for c,ids in members.items():
        if protected.intersection(ids):
            continue
        sub = target.loc[ids]
        groups = sorted(tuple(sorted(v)) for v in sub.groupby(sub).groups.values())
        digest = sha256(repr(groups).encode()).hexdigest()[:16]
        for j,g in enumerate(groups):
            out.loc[list(g)] = f'cluster_{TAXON}_telo_skvrny_{digest}_{j}'
        accepted.append(c)
    return out,len(accepted),len(members)


def salamanders():
    result, audit = {},[]
    for role in ('new0','new1','holdout','test'):
        variants = pd.read_csv(majority.DEST/f'{role}_predictions.csv',dtype=str).set_index('image_id')
        variants.index = variants.index.astype(int)
        stages = pd.read_csv(FULL/f'{role}_stages.csv',dtype=str).set_index('image_id')
        stages.index = stages.index.astype(int)
        if role=='test':
            source = OUT/'107_salamander_density_repeats/test_predictions.csv'
            archived = pd.read_csv(source,dtype=str).set_index('image_id')
            archived.index = archived.index.astype(int)
            previous = archived.rename(columns={'before':'pattern63','five':'density107'})
        else:
            previous = stages
        previous = previous.loc[variants.index]
        assert disagreements(variants.before,previous.density107)==0
        for parent in ('pattern63','density107'):
            base = previous[parent]
            after,accepted,total = proposals(variants.before,variants.majority,base)
            if parent=='density107':
                assert disagreements(variants.majority,after)==0
            idx = variants.index
            y = None if role=='test' else META.identity.loc[idx].to_numpy(dtype=str)
            audit.append(dict(panel=role,parent=parent,accepted=accepted,total=total,
                              **study.audit(base.to_numpy(),after.to_numpy(),y)))
            df = pd.DataFrame({'before':base,'after':after})
            df.to_csv(DEST/f'{role}_{parent}.csv')
            if y is not None:
                result[role,parent] = (y,[base.to_numpy(dtype=str),after.to_numpy(dtype=str)])
    pd.DataFrame(audit).to_csv(DEST/'parent_compatibility.csv',index=False)
    return result


def sample_blocks(y, variants, seed):
    rng = np.random.default_rng(seed)
    out = {'full':np.array([[joint.block(y,p) for p in variants]])}
    for size in (.25,.5,.75):
        runs = []
        for _ in range(128):
            s = rng.choice(len(y),round(size*len(y)),replace=False)
            runs.append([joint.block(y[s],p[s]) for p in variants])
        out[str(size)] = np.array(runs)
    return out


def ari(counts):
    n,t,p,tp = counts.T
    exp = t*p/(n*(n-1.)/2)
    denominator = (t+p)/2-exp
    return np.divide(tp-exp,denominator,out=np.ones_like(exp),where=denominator!=0)


def main():
    salam = salamanders()
    other = {k:v for k,v in joint.controls().items() if k[0]!='salamander'}
    for role,root in [('mixed',joint.LYNX),('full_capped',joint.TRANSFER)]:
        other['lynx',role] = joint.lookup(root/f'{role}_predictions.csv',['before','adapted'],META.identity)
    blocks = {k:sample_blocks(y,p,14801+i) for i,(k,(y,p)) in enumerate(sorted(other.items()))}
    full, subsets = [],[]
    options = itertools.product(('new0','new1'),('pattern63','density107'),('mixed','full_capped'),(0,1),
                                ('2019_20','2021_22'),(0,1),('fresh130a','fresh130b'))
    sampled = {k:sample_blocks(*v,14821+(k[0]=='new1')) for k,v in salam.items() if k[0]!='holdout'}
    for panel,parent,lynx,li,turtle,ti,lizard in options:
        v = sampled[panel,parent]
        cases = [(('lynx',lynx),li),(('turtle',turtle),ti),(('lizard',lizard),0)]
        info = dict(panel=panel,parent=parent,lynx=lynx,lynx_adapted=li,turtle=turtle,turtle_season=ti,lizard=lizard)
        for size in ('full','0.25','0.5','0.75'):
            addition = sum(blocks[k][size][:,i] for k,i in cases)
            before,after = [ari(addition+v[size][:,i]) for i in (0,1)]
            delta = after-before
            other_scores = sum(ari(blocks[key][size][:,index]) for key,index in cases)
            macro_before,macro_after = [(other_scores+ari(v[size][:,i]))/4 for i in (0,1)]
            macro_delta = macro_after-macro_before
            if size=='full':
                labels,pp = salam[panel,parent]
                truth = np.concatenate([np.char.add('s_',labels),*[np.char.add(k[0]+'_',other[k][0]) for k,_ in cases]])
                assert len(truth)==2409
                companions = [np.char.add(k[0]+'_',other[k][1][i]) for k,i in cases]
                observed = [adjusted_rand_score(truth,np.concatenate([np.char.add('s_',p),*companions])) for p in pp]
                np.testing.assert_allclose(observed,[before[0],after[0]],atol=1e-12)
                np.testing.assert_allclose(macro_delta[0],
                    (adjusted_rand_score(labels,pp[1])-adjusted_rand_score(labels,pp[0]))/4,atol=1e-12)
                full.append(dict(**info,before=before[0],after=after[0],delta=delta[0],
                                 macro_before=macro_before[0],macro_after=macro_after[0],macro_delta=macro_delta[0]))
            else:
                subsets.extend(dict(**info,fraction=size,rep=i,delta=d,macro_delta=macro_delta[i]) for i,d in enumerate(delta))
    complete = pd.DataFrame(full)
    complete.to_csv(DEST/'full_panels.csv',index=False)
    samples = pd.DataFrame(subsets)
    samples.to_csv(DEST/'public_scenarios.csv.gz',index=False)
    summary = samples.groupby(['panel','parent','fraction']).delta.agg(
        n='size',positive=lambda x:(x>1e-12).mean(),unchanged=lambda x:(x.abs()<1e-12).mean(),median='median',
        tenth=lambda x:x.quantile(.1),ninetieth=lambda x:x.quantile(.9))
    summary.to_csv(DEST/'sensitivity.csv')
    macro = samples.groupby(['panel','parent','fraction']).macro_delta.agg(
        n='size',positive=lambda x:(x>1e-12).mean(),unchanged=lambda x:(x.abs()<1e-12).mean(),median='median',
        tenth=lambda x:x.quantile(.1),ninetieth=lambda x:x.quantile(.9))
    macro.to_csv(DEST/'macro_sensitivity.csv')
    decision = dict(metric='mean_species_ari',all_positive=bool(complete.macro_delta.gt(0).all()),
                    macro_smallest=float(complete.macro_delta.min()),macro_largest=float(complete.macro_delta.max()),
                    pooled_all_positive=bool(complete.delta.gt(0).all()),panels=len(complete),
                    smallest=float(complete.delta.min()),largest=float(complete.delta.max()))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(decision,flush=True)


if __name__=='__main__':
    main()
