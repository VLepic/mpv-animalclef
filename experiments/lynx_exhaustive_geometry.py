"""Compare direct geometric decisions with and without image retrieval pruning."""
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments import lynx_registered_fur as fur
from experiments import lynx_registered_fur_eval as rules
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_exhaustive_flanks import DEST as ALL, requested
from experiments.lynx_geometry_transfer import DEST as TRANSFER, ROLES
from experiments.lynx_geometry_transfer_eval import apply_rule, geometry_model

DEST = OUT/'118_lynx_exhaustive_geometry'
CUT = 0.9928135905001882


def new_panels():
    bases = {r:pd.read_csv(TRANSFER/f'{r}_bases.csv',dtype={'planned':str}).set_index('image_id').planned for r in ROLES}
    targets = {r:requested(base) for r,base in bases.items()}
    wanted = set.union(*targets.values())
    cache = {}
    sources = [*sorted(ALL.glob('*_pairs.csv.gz')),*sorted(TRANSFER.glob('*_pairs.csv.gz'))]
    for path in sources:
        for a,b,*values in pd.read_csv(path,usecols=['a','b',*fur.FKEYS])[['a','b',*fur.FKEYS]].itertuples(index=False,name=None):
            key = min(a,b),max(a,b)
            if key in wanted:
                cache[key] = values
    missing = sorted(wanted-cache.keys())
    if missing:
        cv2.setNumThreads(1)
        ids,fur.START,fur.XY,fur.DESC,pixels,fur.SEEN = fur.prepare()
        fur.GRAY = pixels.astype('f')
        pos = ids.get_indexer(np.array(missing).ravel()).reshape(-1,2)
        assert pos.min()>=0
        with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as workers:
            for key,values in zip(missing,workers.map(fur.verify,np.sort(pos,axis=1),chunksize=48),strict=True):
                cache[key] = values
    for role,edges in targets.items():
        records = [(a,b,*cache[a,b]) for a,b in sorted(edges)]
        pd.DataFrame(records,columns=['a','b',*fur.FKEYS]).to_csv(DEST/f'{role}_local.csv.gz',index=False)
    stats = dict(all_pairs=len(wanted),reused=len(wanted)-len(missing),new=len(missing))
    (DEST/'comparisons.json').write_text(json.dumps(stats,indent=2)+'\n')


def global_matrices():
    matrices = {}
    for name,path,field in [('miew',OUT/'62_reference_gallery/lynx/miew.npz','vectors'),
                            ('lora',OUT/'60_species_lora/lynx/vectors.npz','adapted')]:
        with np.load(path) as data:
            ids = pd.Index(data['image_id'])
            v = normalize(data[field])
            matrices[name] = (ids,v@v.T)
    return matrices


def main():
    if not all((DEST/f'{role}_local.csv.gz').exists() for role in ROLES):
        new_panels()
    matrices = global_matrices()
    model = geometry_model()
    report,changes = [],[]
    bases = fur.parents()
    del bases['train']
    for role in ROLES:
        bases[role] = pd.read_csv(TRANSFER/f'{role}_bases.csv',dtype={'planned':str}).set_index('image_id').planned
    for role,base in bases.items():
        folder = TRANSFER if role in ROLES else fur.DEST
        shortened = pd.read_csv(folder/f'{role}_pairs.csv.gz')
        label = 'development' if role=='cal' else 'planned'
        path = DEST/f'{role}_local.csv.gz' if role in ROLES else ALL/f'{role}_{label}_pairs.csv.gz'
        full = pd.read_csv(path)
        assert set(full[['a','b']].itertuples(index=False,name=None))==requested(base)
        original = {tuple(sorted(pair)) for pair in shortened[['a','b']].itertuples(index=False,name=None)}
        first = np.array([(a,b) in original for a,b in full[['a','b']].itertuples(index=False,name=None)])
        if 'in_shortlist' in full:
            assert np.array_equal(full.in_shortlist,first)
        for name,(ids,m) in matrices.items():
            a,b = ids.get_indexer(full.a),ids.get_indexer(full.b)
            assert min(a.min(),b.min())>=0
            full[name] = m[a,b]
        old,short_moves,short_edges = apply_rule(base,shortened,model,CUT)
        if role!='cal':
            filename = folder/f'{role}_predictions.csv'
            field = 'planned_geometry'
            archived = pd.read_csv(filename,dtype={field:str}).set_index('image_id')[field]
            assert archived.equals(old)
        # Verify the recomputed cosine features and decision on exactly the old retrieved pairs.
        check,_,_ = apply_rule(base,full[first],model,CUT)
        assert check.equals(old),(role,'shortlist reproduction')
        new,full_moves,full_edges = apply_rule(base,full,model,CUT)
        geometry = full.inliers.ge(np.log1p(4)-1.e-6).to_numpy()
        outside = full[geometry&~first].copy()
        scores = model.predict_proba(outside[rules.FEATURES['geometry']])[:,1] if len(outside) else np.array([])
        s = set(short_edges[['a','b']].itertuples(index=False,name=None))
        f = set(full_edges[['a','b']].itertuples(index=False,name=None))
        correct = None if role=='test' else sum(META.identity.at[a]==META.identity.at[b] for a,b in f)
        stats = dict(role=role,required_pairs=len(full),outside=int((~first).sum()),outside_geometry=len(outside),
                     outside_above_cut=int((scores>=CUT).sum()),short_proposals=len(rules.shortlist(shortened,model,'geometry',base,False)),
                     full_proposals=len(rules.shortlist(full,model,'geometry',base,False)),short_moves=len(short_moves),
                     full_moves=len(full_moves),short_added=len(s),full_added=len(f),correct=correct,
                     extra_vs_short=len(f-s),lost_vs_short=len(s-f))
        if role!='test':
            y = META.identity.loc[base.index]
            stats['short_ari'] = adjusted_rand_score(y,old)
            stats['full_ari'] = adjusted_rand_score(y,new)
            stats['delta_vs_short'] = stats['full_ari']-stats['short_ari']
        for a,b in sorted(f|s):
            changes.append(dict(role=role,a=a,b=b,short=(a,b) in s,full=(a,b) in f,
                                correct=None if role=='test' else META.identity.at[a]==META.identity.at[b]))
        pd.DataFrame({'planned':base,'short':old,'exhaustive':new}).to_csv(DEST/f'{role}_predictions.csv')
        report.append(stats)
    stats = pd.DataFrame(report).set_index('role')
    edges = pd.DataFrame(changes)
    stats.to_csv(DEST/'evaluation.csv')
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    heldout = stats.drop(index=['cal','test'])
    known = edges[~edges.role.isin(['cal','test'])]
    previous = set(known.loc[known.short,['a','b']].itertuples(index=False,name=None))
    added = known[known.full & ~known.short & known.correct.eq(True)]
    evidence = set(added[['a','b']].itertuples(index=False,name=None))-previous
    new_roles = set(r.role for r in added.itertuples() if (r.a,r.b) in evidence)
    animals = {META.identity.at[a] for a,b in evidence}
    vetted = stats.drop(index='test')
    precision_ok = (vetted.correct>=.95*vetted.full_added).all()
    different = bool(stats.at['test','extra_vs_short']+stats.at['test','lost_vs_short']>0)
    approved = bool(different and len(evidence)>=3 and len(new_roles)>=2 and len(animals)>=2
                    and heldout.delta_vs_short.min()>=0 and precision_ok)
    if approved:
        parent = fur.PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(parent.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        test = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(parent).set_index('image_id').loc[test.index,'cluster'].equals(test.planned)
        export(parent,{'LynxID2025':test.exhaustive},DEST,filename='rysi_vsechny_geometricke_shody_malych_skupin.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(different_test=different,new_correct=len(evidence),
        individuals=len(animals),panels=sorted(new_roles),exported=approved),indent=2)+'\n')
    print(stats.to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
