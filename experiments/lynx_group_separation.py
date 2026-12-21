"""Use same-animal group contrasts as an identity-excluded null for density splits."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import graphs
from experiments.lynx_cluster_outliers import local_similarity
from experiments.lynx_density_subgroups import DEST as DENSITY, ROLES, evaluate
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_merge_compatibility import stages_for

DEST=graphs.OUT/'89_lynx_group_separation'
METHODS=('global','fur')


def contrasts(ids,parts,meta,matrices):
    pos=meta.index.get_indexer(ids)
    if (pos<0).any():raise ValueError('Unknown image in contrast')
    views=meta.loc[ids].orientation.to_numpy()
    masks=np.stack(parts)
    result=np.zeros((len(parts),len(matrices)))
    weights=np.zeros_like(result)
    for side in ('left','right'):
        selected=np.flatnonzero(views==side)
        if len(selected)<4:continue
        for col,full in enumerate(matrices):
            sim=full[np.ix_(pos[selected],pos[selected])]
            valid=np.isfinite(sim).sum(axis=1)>=2
            usable=selected[valid]
            if len(usable)<4:continue
            sim=sim[np.ix_(valid,valid)]
            a,b=np.triu_indices(len(usable),1)
            distances=sim[a,b]
            assert np.isfinite(distances).all()
            spread=max(.001,distances.std())
            l=masks[:,usable]
            n=l.sum(axis=1)
            ok=(n>=2)&(len(usable)-n>=2)
            if not ok.any():continue
            first,second=l[ok][:,a],l[ok][:,b]
            intra1=first&second
            intra2=~first&~second
            across=first^second
            def average(mask):
                return (mask*distances).sum(axis=1)/mask.sum(axis=1)
            gap=(np.minimum(average(intra1),average(intra2))-average(across))/spread
            w=np.minimum(n[ok],len(usable)-n[ok])
            result[ok,col]+=w*gap
            weights[ok,col]+=w
    result=np.divide(result,weights,out=np.full_like(result,np.nan),where=weights>0)
    return {'global':np.minimum(result[:,0],result[:,1]),'fur':np.minimum(result[:,1],result[:,2])}


def seed_splits(ids,meta,miew,rng):
    pos=meta.index.get_indexer(ids)
    sub=miew[np.ix_(pos,pos)]
    n=len(ids)
    masks=[]
    for _ in range(12):
        a=int(rng.integers(n))
        low=np.argsort(sub[a],kind='stable')[:max(2,n//4)]
        b=rng.choice(low[low!=a])
        order=np.argsort(sub[a]-sub[b],kind='stable')
        size=max(3,round(n*rng.choice([.15,.25,.35,.50])))
        chosen=np.zeros(n,dtype=bool)
        chosen[order[:size]]=True
        masks.append(chosen)
    return masks


def simulations(meta,matrices):
    photos=meta[meta.split.eq('train')&meta.orientation.isin(['left','right'])]
    population={name:pd.Index(ix) for name,ix in photos.groupby('identity').groups.items() if len(ix)>=15}
    rng=np.random.default_rng(89)
    records=[]
    for name,pool in population.items():
        others={k:v for k,v in population.items() if k!=name}
        negative=pd.Index(np.concatenate(list(others.values())))
        ix=meta.index.get_indexer(negative)
        for seed in range(24):
            n=min(len(pool),rng.choice([15,24,40,65,90]))
            sample=rng.choice(pool,n,replace=False)
            count=min(max(3,round(n*rng.uniform(.15,.48))),n-3)
            core=sample[count:]
            ref=meta.index.get_indexer(core)
            strength=matrices[0][np.ix_(ix,ref)].max(axis=1)
            best_names=photos.loc[negative[np.argsort(-strength,kind='stable')]].identity.drop_duplicates().iloc[:4]
            other=rng.choice(best_names)
            available=others[other]
            other_pos=meta.index.get_indexer(available)
            close=matrices[0][np.ix_(other_pos,ref)].max(axis=1)
            pick=available[np.argsort(-close)[:min(len(available),2*count)]]
            added=rng.choice(pick,min(count,len(pick)),replace=False)
            for kind,keys,donor in [('pure',sample,''),('mixture',np.r_[core,added],other)]:
                ids=pd.Index(rng.permutation(keys),name='image_id')
                cuts=seed_splits(ids,meta,matrices[0],rng)
                values=contrasts(ids,cuts,meta,matrices)
                truth=photos.loc[ids].identity.to_numpy()
                for method,score in values.items():
                    finite=np.isfinite(score)
                    best=np.nanargmax(score) if finite.any() else None
                    good=total=0
                    if best is not None:
                        z=cuts[best]
                        pairs=truth[z,None]!=truth[None,~z]
                        good=int(pairs.sum());total=pairs.size
                    records.append(dict(identity=name,other=donor,kind=kind,seed=seed,method=method,
                                        images=len(ids),score=score[best] if best is not None else np.nan,
                                        wrong=good,removed=total))
    return pd.DataFrame(records)


def null_cut(group):
    v=group[group.score.notna()].sort_values('score')
    w=1/v.groupby('identity').identity.transform('size').to_numpy()
    return float(v.score.iloc[np.searchsorted(np.cumsum(w),.975*w.sum())])


def single_split_effects(role, stages, edges, locations, options, meta):
    """Measure what each split could change after restoring the graph's direct links."""
    records = []
    for candidate in options.itertuples(index=False):
        _, report, _ = evaluate(role, stages, edges, locations, {candidate.key}, meta)
        records.append(dict(role=role, key=candidate.key, seed=candidate.seed,
                            raw_removed=candidate.cut_pairs, raw_wrong=candidate.wrong_cut,
                            **report))
    return records


def main():
    banks=Banks();meta=banks.meta
    matrices=[*banks.global_sim,local_similarity(banks)]
    simulation=simulations(meta,matrices)
    simulation.to_csv(DEST/'simulations.csv',index=False)
    scores=[];results=[];controls=[];effects=[];cuts=[];individual=[]
    for role in ROLES:
        stages=stages_for(role)
        table=pd.read_csv(DENSITY/f'{role}_options.csv')
        members=pd.read_csv(DENSITY/f'{role}_members.csv')
        edges=list(pd.read_csv(DENSITY/f'{role}_protected.csv').itertuples(index=False,name=None))
        hidden=set(meta.loc[stages.index].identity.dropna())
        training=simulation[~simulation.identity.isin(hidden)&~simulation.other.isin(hidden)]
        limits={}
        for method in METHODS:
            samples=training[training.method.eq(method)&training.kind.eq('pure')]
            limits[method]=null_cut(samples)
            cuts.append(dict(role=role,method=method,cut=limits[method],donors=samples.identity.nunique(),episodes=len(samples)))
            for kind,v in simulation[simulation.method.eq(method)&simulation.identity.isin(hidden)].groupby('kind'):
                # Both donors must be held out for testing mixed controls.
                if kind=='mixture':v=v[v.other.isin(hidden)]
                accepted=v[v.score>limits[method]]
                controls.append(dict(role=role,method=method,kind=kind,total=len(v),accepted=len(accepted),
                                     photosets=accepted.identity.nunique(),removed=accepted.removed.sum(),wrong=accepted.wrong.sum()))
        locations={}
        for seed,block in table.groupby('seed'):
            group=stages.index[stages.A_HDBSCAN.eq(seed)]
            opts=[]
            for key in block.key:
                ids=members.loc[members.key.eq(key),'image_id']
                assert ids.isin(group).all() and len(ids)>0
                locations[key]=stages.index.get_indexer(ids)
                opts.append(group.isin(ids))
            values=contrasts(group,opts,meta,matrices)
            for method in METHODS:
                table.loc[block.index,method+'_contrast']=values[method]
        decisions={}
        for method in METHODS:
            col=method+'_contrast'
            selected=table[table[col]>limits[method]].sort_values([col,'key'],ascending=[False,True])
            decisions[method]=set(selected.drop_duplicates('seed').key)
        scores.append(table.assign(role=role))
        decisions['agreement']=decisions['global']&decisions['fur']
        output=pd.DataFrame({'base':stages.final})
        for name,keys in decisions.items():
            pred,report,items=evaluate(role,stages,edges,locations,keys,meta)
            results.append(dict(role=role,method=name,**report))
            effects.extend(dict(role=role,method=name,**row) for row in items)
            output[name]=pred
        output.to_csv(DEST/f'{role}_predictions.csv')
        individual.extend(single_split_effects(role, stages, edges, locations, table, meta))
    pd.concat(scores,ignore_index=True).to_csv(DEST/'options.csv',index=False)
    pd.DataFrame(individual).to_csv(DEST/'individual_effects.csv',index=False)
    for filename,rows in [('evaluation',results),('controls',controls),('group_effects',effects),('thresholds',cuts)]:
        pd.DataFrame(rows).to_csv(DEST/f'{filename}.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
