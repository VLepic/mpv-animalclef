"""Look for reciprocal cluster merges supported by repeated changes of neighbourhood."""
from itertools import combinations, product
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import salamander_density_repeats as repeated
from experiments import salamander_density_transfer as transfer
from experiments import salamander_reference_overlap as overlap
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit

DEST = OUT/'111_salamander_density_merges'
REPEATS = [f'{seed}_{side}' for seed in repeated.SEEDS for side in repeated.SIDES]
RULES = list(product((10,8),(48,24,12,0)))


def read(path):
    frame = pd.read_csv(path,dtype=str).set_index('image_id')
    frame.index = frame.index.astype(int)
    return frame


def cohorts():
    for role in ('panel0','panel1','holdout','test','full','unseen'):
        f,runs = repeated.read_groups(role)
        cols = {f'{seed}_{side}':p[side] for seed,p in runs.items() for side in repeated.SIDES}
        matrix = pd.DataFrame({'before':f.density,'all':f['all'],**cols})
        yield ('holdout_disjoint' if role=='holdout' else role),matrix,f.before
    for role in ('new0','new1'):
        f = read(transfer.DEST/f'{role}_densities.csv')
        yield role,f,read(transfer.DEST/f'{role}_predictions.csv').pattern
    for role in ('holdout','panel0','panel1'):
        f = read(overlap.DEST/f'{role}_mixed_densities.csv')
        yield f'mixed_{role}',f,read(overlap.DEST/f'{role}_parents.csv').before


def candidates(role,frame,base,rows,spots):
    assert frame.index.equals(base.index)
    grouped = {}
    for group,keys in base.groupby(base).groups.items():
        view = rows.orientation.loc[keys]
        expanded = frame['all'].loc[keys]
        if len(keys)>4 or view.nunique()!=1 or view.iloc[0] not in ('top','right') or expanded.nunique()!=1:
            continue
        grouped.setdefault((expanded.iloc[0],view.iloc[0]),[]).append((group,keys))
    result = []
    for (_,view),groups in grouped.items():
        for (one,a),(two,b) in combinations(groups,2):
            if len(a)*len(b)>12 or set(frame.before.loc[a])&set(frame.before.loc[b]):
                continue
            keys = a.append(b)
            votes = int(frame.loc[keys,REPEATS].nunique().eq(1).sum())
            if votes<8:
                continue
            pos_a,pos_b = rows.index.get_indexer(a),rows.index.get_indexer(b)
            assert min(pos_a.min(),pos_b.min())>=0
            raw = spots[np.ix_(pos_a,pos_b)]
            row = dict(role=role,one=one,two=two,n1=len(a),n2=len(b),view=view,votes=votes,peak=int(raw.max()))
            for limit in (0,12,24,48):
                hits = raw>=limit
                need = min(2,len(a),len(b))
                row[f'support{limit}'] = min(hits.any(0).sum(),hits.any(1).sum())>=need
            result.append(row)
    return pd.DataFrame(result,columns=['role','one','two','n1','n2','view','votes','peak',*(f'support{i}' for i in [0,12,24,48])])


def merge(base,eligible):
    best = {}
    ties = set()
    for r in eligible.itertuples():
        rank = (r.votes,r.peak)
        for group,other in [(r.one,r.two),(r.two,r.one)]:
            if group not in best or rank>best[group][0]:
                best[group] = rank,other
                ties.discard(group)
            elif rank==best[group][0]:
                ties.add(group)
    pred = base.copy()
    chosen = []
    for r in eligible.itertuples():
        if r.one in ties or r.two in ties or best[r.one][1]!=r.two or best[r.two][1]!=r.one:
            continue
        pred.loc[base.eq(r.two)] = r.one
        chosen.append((r.one,r.two))
    return pred,chosen


def select(results,changes):
    for votes,limit in RULES:
        frame = results[results.votes.eq(votes)&results.limit.eq(limit)].set_index(['role','domain'])
        main = ['panel0','panel1','mixed_holdout','new0','new1','mixed_panel0','mixed_panel1']
        scores = frame.loc[[(role,'all') for role in main]]
        if frame.loc[('test','all'),'added']==0 or not scores.delta.ge(0).all():
            continue
        if not (scores.correct_added>=.95*scores.added).all():
            continue
        delta = scores.droplevel('domain').delta
        if not delta.loc[['panel0','panel1']].gt(0).all():
            continue
        if not delta.loc[['new0','new1']].gt(0).any() or not delta.loc[['mixed_panel0','mixed_panel1']].gt(0).any():
            continue
        if frame.loc[('mixed_holdout','unseen'),'delta']<0:
            continue
        c = changes[changes.votes.eq(votes)&changes.limit.eq(limit)&changes.role.isin(main)&changes.correct.eq(True)]
        if META.identity.loc[c.a].nunique()>=3:
            return votes,limit
    return None


def main():
    rows,spots,_ = load()
    reports, additions, inventories = [],[],[]
    for role,frame,base in cohorts():
        proposed = candidates(role,frame,base,rows,spots)
        inventories.append(proposed)
        target = pd.DataFrame({'before':base})
        for votes,limit in RULES:
            eligible = proposed[proposed.votes.ge(votes)&proposed[f'support{limit}'].eq(True)]
            pred,joins = merge(base,eligible)
            target[f'v{votes}_s{limit}'] = pred
            pairs = []
            for one,two in joins:
                for a,b in product(base.index[base.eq(one)],base.index[base.eq(two)]):
                    correct = None if role=='test' else rows.at[a,'identity']==rows.at[b,'identity']
                    pairs.append(dict(role=role,votes=votes,limit=limit,a=min(a,b),b=max(a,b),
                                      original_1=one,original_2=two,correct=correct))
            additions.extend(pairs)
            for domain in ('all','unseen') if role!='test' else ('all',):
                ids = base.index if domain=='all' else base.index[~rows.known_in_gallery.loc[base.index]]
                if len(ids)<2:
                    continue
                truth = None if role=='test' else rows.identity.loc[ids].to_numpy(dtype=str)
                old,new = base.loc[ids],pred.loc[ids]
                stats = audit(old.to_numpy(),new.to_numpy(),truth)
                assert stats['removed']==0 and (domain!='all' or stats['added']==len(pairs))
                if truth is not None:
                    stats['base_ari'] = adjusted_rand_score(truth,old)
                    stats['delta'] = stats['ari']-stats['base_ari']
                reports.append(dict(role=role,domain=domain,votes=votes,limit=limit,candidates=len(eligible),
                                    merges=len(joins),images=len(ids),**stats))
        target.to_csv(DEST/f'{role}_predictions.csv')
    results = pd.DataFrame(reports)
    changes = pd.DataFrame(additions,columns=['role','votes','limit','a','b','original_1','original_2','correct'])
    results.to_csv(DEST/'evaluation.csv',index=False)
    changes.to_csv(DEST/'added_pairs.csv',index=False)
    pd.concat(inventories,ignore_index=True).to_csv(DEST/'candidates.csv',index=False)
    config = select(results,changes)
    if config is not None:
        votes,limit = config
        target = read(DEST/'test_predictions.csv')
        base = OUT/'63_salamander_pattern/autonomous.csv'
        assert hashlib.sha256(base.read_bytes()).hexdigest()=='b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
        assert read(base).cluster.loc[target.index].equals(target.before)
        export(base,{'SalamanderID2025':target[f'v{votes}_s{limit}']},DEST,
               filename='mloci_spojeni_skupin_potvrzene_referencnimi_fotkami.csv')


if __name__=='__main__':
    main()
