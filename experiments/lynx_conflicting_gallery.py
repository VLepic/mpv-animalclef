"""Use two independently identified lynxes to seed a split inside an existing group."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import lynx_registered_fur as fur
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_flank_gallery import Banks, best
from experiments.lynx_flank_tokens import DEST as GALLERY
from experiments.lynx_geometry_transfer import DEST as TRANSFER, ROLES
from experiments.lynx_geometry_transfer_eval import geometry_model
from experiments.lynx_registered_fur_eval import FEATURES
from experiments.pattern_clusters import audit

DEST = OUT/'119_lynx_conflicting_gallery'
MODES = ('control','agreement')
SCENARIOS = ('full','half_a','half_b')


def panels():
    cases = {role:v for role,v in fur.parents().items() if role not in ('cal','train')}
    for role in ROLES:
        cases[role] = pd.read_csv(TRANSFER/f'{role}_bases.csv',dtype={'planned':str}).set_index('image_id').planned
    return cases


def geometry(role,model):
    directory = TRANSFER if role in ROLES else fur.DEST
    data = pd.read_csv(directory/f'{role}_pairs.csv.gz')
    d = data[data.inliers.ge(np.log1p(4)-1.e-6)]
    p = model.predict_proba(d[FEATURES['geometry']])[:,1]
    return d.loc[p>=0.9928135905001882,['a','b']].to_numpy(dtype=int)


def large_groups(base):
    return {str(k):idx for k,idx in base.groupby(base,sort=False).groups.items() if len(idx)>=8}


def anchored_votes(banks,queries,refs,models):
    f = banks.features(queries,refs,banks.meta.identity).assign(episode=0)
    chosen = {}
    for name in ('multi','fur'):
        model,cut = models[name]
        votes = best(f,model,name).set_index('query')
        chosen[name] = votes.candidate.where(votes.support & votes.score.ge(cut))
    out = pd.DataFrame(chosen)
    out['candidate'] = out.multi.where(out.multi.eq(out.fur))
    out['truth'] = banks.meta.identity.loc[out.index]
    out['in_gallery'] = out.truth.isin(banks.meta.identity.loc[refs])
    return out


def make_votes(cases,banks):
    tables = []
    train = banks.meta.index[banks.meta.split.eq('train')]
    rng = np.random.default_rng(119)
    halves = np.array_split(rng.permutation(sorted(banks.meta.identity.loc[train].unique())),2)
    masks = {'full':train,'half_a':train[banks.meta.identity.loc[train].isin(halves[0])],
             'half_b':train[banks.meta.identity.loc[train].isin(halves[1])]}
    models = joblib.load(GALLERY/'calibrated_models.joblib')
    pools = [('shadow',['mixed','familiar','unseen']),('transfer',list(ROLES)),('old',['holdout','extra']),('test',['test'])]
    for pool,roles in pools:
        exclude = pd.Index(np.unique(np.concatenate([cases[r].index for r in roles])))
        queries = pd.Index(np.unique(np.concatenate([idx for r in roles for idx in large_groups(cases[r]).values()])))
        for scenario,mask in masks.items():
            refs = mask.difference(exclude)
            assert refs.intersection(exclude).empty
            found = anchored_votes(banks,queries,refs,models)
            tables.append(found.reset_index().assign(pool=pool,scenario=scenario,references=len(refs),
                                                       reference_animals=banks.meta.identity.loc[refs].nunique()))
        print(pool,'queries',len(queries),flush=True)
    votes = pd.concat(tables,ignore_index=True)
    votes.to_csv(DEST/'votes.csv',index=False)
    archived = pd.read_csv(GALLERY/'votes.csv')
    archived = archived[archived.role.eq('test') & archived.scenario.eq('known')].set_index(['method','query'])
    test = votes[votes.pool.eq('test') & votes.scenario.eq('full')].set_index('query')
    for name in ('multi','fur'):
        old = archived.loc[name].reindex(test.index)
        assert test[name].fillna('').equals(old.candidate.where(old.accepted).fillna(''))
    return votes


def blocks(keys,edges):
    a,b = (keys.get_indexer(edges[:,i]) for i in (0,1))
    keep = (a>=0)&(b>=0)
    adjacency = np.zeros((len(keys),len(keys)),bool)
    adjacency[a[keep],b[keep]] = True
    return connected_components(adjacency,directed=False)[1]


def weights(sim,k=7):
    distance = np.maximum(0,1.-sim.astype(float))
    np.fill_diagonal(distance,np.inf)
    depth = min(k,len(sim)-1)
    neighbors = np.argsort(distance,axis=1,kind='stable')[:,:depth]
    scale = np.maximum(np.take_along_axis(distance,neighbors[:,-1:],axis=1).ravel(),1.e-5)
    weight = np.exp(-distance**2/(scale[:,None]*scale[None,:]))
    # A small dense background gives unseeded components a path to the labelled nodes.
    sparse = np.zeros_like(weight)
    np.put_along_axis(sparse,neighbors,np.take_along_axis(weight,neighbors,axis=1),axis=1)
    return np.maximum(sparse,sparse.T)+1.e-6*weight+1.e-12


def harmonic(sim,parts,seeds):
    n = len(seeds)
    w = np.zeros((n,n))
    np.add.at(w,(parts[:,None],parts[None,:]),weights(sim))
    np.fill_diagonal(w,0)
    lap = np.diag(w.sum(axis=1))-w
    known = seeds>=0
    probability = seeds.copy().astype(float)
    if not known.all():
        probability[~known] = np.linalg.solve(lap[np.ix_(~known,~known)],w[np.ix_(~known,known)]@seeds[known])
    return probability


def divide(keys,anchors,parts,matrices,mode):
    count = anchors.value_counts()
    if len(count)!=2:
        return None,'need_two_names'
    if mode=='agreement' and count.min()<2:
        return None,'need_two_photos_each'
    names = sorted(count.index)
    seeds = np.full(parts.max()+1,-1,int)
    for i,name in anchors.dropna().items():
        at = parts[keys.get_loc(i)]
        label = names.index(name)
        if seeds[at] not in (-1,label):
            return None,'protected_conflict'
        seeds[at] = label
    prob = harmonic(matrices[0],parts,seeds)
    if mode=='agreement':
        second = harmonic(matrices[1],parts,seeds)
        if np.any((prob>=.5)!=(second>=.5)):
            return None,'encoders_disagree'
        if min(np.abs(2*prob-1).min(),np.abs(2*second-1).min())<.15:
            return None,'weak_margin'
    if np.isclose(prob,.5,atol=1.e-10,rtol=0).any():
        return None,'tie'
    return (prob[parts]>.5),'accepted'


def main():
    cases = panels()
    banks = Banks()
    votes = make_votes(cases,banks)
    clusters,metrics,links,quality = [],[],[],[]
    model = geometry_model()
    for role,base in cases.items():
        group_map = large_groups(base)
        pool = 'test' if role=='test' else 'old' if role in ('extra','holdout') else 'transfer' if role in ROLES else 'shadow'
        edges = geometry(role,model)
        ids = banks.meta.index
        prepared = {}
        for name,keys in group_map.items():
            pos = ids.get_indexer(keys)
            prepared[name] = (blocks(keys,edges),[s[np.ix_(pos,pos)] for s in banks.global_sim])
        truth = None if role=='test' else META.identity.loc[base.index]
        output = pd.DataFrame({'planned':base})
        for scenario in SCENARIOS:
            scores = votes[votes.pool.eq(pool)&votes.scenario.eq(scenario)].set_index('query')
            query_keys = pd.Index(np.concatenate(list(group_map.values())))
            q = scores.loc[scores.index.intersection(query_keys)]
            accepted = q[q.candidate.notna()]
            correct = None if truth is None else int(accepted.candidate.eq(accepted.truth).sum())
            quality.append(dict(role=role,scenario=scenario,large_groups=len(group_map),images=len(query_keys),
                                queries=len(q),votes=len(accepted),correct=correct,
                                absent_accepted=None if truth is None else int((~accepted.in_gallery).sum())))
            for mode in MODES:
                pred = base.copy()
                for name,keys in group_map.items():
                    anchors = q.candidate.reindex(keys)
                    part,reason = divide(keys,anchors,*prepared[name],mode)
                    row = dict(role=role,scenario=scenario,mode=mode,group=name,images=len(keys),votes=anchors.count(),
                               voted_names=anchors.nunique(),reason=reason,
                               true_identities=None if truth is None else truth.loc[keys].nunique(),removed=0,correct=0)
                    if part is not None:
                        if part.sum()>len(keys)/2:
                            part = ~part
                        pred.loc[keys[part]] = name+'_galerie119'
                        y1,y2 = keys[part],keys[~part]
                        row['removed'] = len(y1)*len(y2)
                        row['correct'] = None if truth is None else int((truth.loc[y1].to_numpy()[:,None]!=truth.loc[y2].to_numpy()).sum())
                        links.extend(dict(role=role,scenario=scenario,mode=mode,group=name,a=min(a,b),b=max(a,b),
                                          correct=None if truth is None else truth.at[a]!=truth.at[b]) for a in y1 for b in y2)
                    clusters.append(row)
                stats = audit(base.to_numpy(),pred.to_numpy(),None if truth is None else truth.to_numpy())
                assert stats['added']==0
                if truth is not None:
                    stats['base_ari'] = adjusted_rand_score(truth,base)
                    stats['delta'] = stats['ari']-stats['base_ari']
                metrics.append(dict(role=role,scenario=scenario,mode=mode,**stats))
                output[scenario+'_'+mode] = pred
        output.to_csv(DEST/f'{role}_predictions.csv')
    stats = pd.DataFrame(metrics)
    groups = pd.DataFrame(clusters)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    groups.to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(links,columns=['role','scenario','mode','group','a','b','correct']).to_csv(DEST/'removed_pairs.csv.gz',index=False)
    pd.DataFrame(quality).to_csv(DEST/'vote_quality.csv',index=False)
    main_stats = stats[stats['mode'].eq('agreement') & stats.role.ne('test')]
    full = main_stats[main_stats.scenario.eq('full')].set_index('role')
    accepted = groups[groups['mode'].eq('agreement') & groups.scenario.eq('full') & groups.reason.eq('accepted')]
    known = accepted[accepted.role.ne('test') & accepted.correct.eq(accepted.removed)]
    test = accepted[accepted.role.eq('test')]
    distinct_sets = {frozenset(cases[r.role].index[cases[r.role].eq(r.group)]) for r in known.itertuples()}
    can_export = (len(test)>0 and len(distinct_sets)>=2 and full.at['mixed','delta']>0 and full.loc[list(ROLES),'delta'].max()>0
                  and main_stats.delta.min()>=0 and (main_stats.wrong_removed>=.95*main_stats.removed).all()
                  and test.removed.max()<=known.removed.max())
    if can_export:
        src = fur.PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(src).set_index('image_id').loc[pred.index,'cluster'].equals(pred.planned)
        export(src,{'LynxID2025':pred.full_agreement},DEST,filename='rysi_deleni_podle_dvou_galerijnich_identit.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(can_export),test_groups=len(test),
                                                     distinct_fully_correct_groups=len(distinct_sets)),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
