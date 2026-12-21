"""Fit the precision of whole-branch cuts using other natural lynx clusters."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_conflicting_gallery import large_groups
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_geometry_transfer import ROLES
from experiments.lynx_registered_fur import PANEL
from experiments.lynx_resampled_groups import DEST as DRAW, ENCODERS, cases
from experiments.lynx_resampled_groups_eval import evaluate
from experiments.pattern_clusters import audit

DEST = OUT/'121_lynx_cut_precision'
COSINES = [prefix+suffix for prefix in ('miew','lora') for suffix in ('','_rank_low','_rank_high')]
BODY = COSINES+['same_view','both_flanks']
FEATURES = {'body':BODY,'full':BODY+[prefix+suffix for prefix in ENCODERS for suffix in ('_assigned','_conditional')]}
CUTS = [*list(np.arange(55,100,5)/100),.975,.99]


def pairs(role,base,banks):
    seen = pd.read_csv(DRAW/f'{role}_resamples.csv.gz').query('original')
    labels = [seen.pivot(index='image_id',columns='rep',values=name).reindex(base.index).fillna(-2).to_numpy() for name in ENCODERS]
    frames = []
    for group,keys in large_groups(base).items():
        ids = banks.meta.index.get_indexer(keys)
        i,j = np.triu_indices(len(keys),1)
        d = pd.DataFrame({'group':group,'a':keys[i],'b':keys[j]})
        for name,sim in zip(('miew','lora'),banks.global_sim,strict=True):
            scores = sim[np.ix_(ids,ids)].copy()
            np.fill_diagonal(scores,-np.inf)
            ranks = (rankdata(scores,method='average',axis=1)-2)/(len(keys)-2)
            d[name] = scores[i,j]
            d[name+'_rank_low'] = np.minimum(ranks[i,j],ranks[j,i])
            d[name+'_rank_high'] = np.maximum(ranks[i,j],ranks[j,i])
        view = META.orientation.loc[keys].fillna('unknown').to_numpy()
        d['same_view'] = view[i]==view[j]
        flank = np.isin(view,['left','right'])
        d['both_flanks'] = flank[i]&flank[j]
        pos = base.index.get_indexer(keys)
        for name,record in zip(ENCODERS,labels,strict=True):
            a,b = record[pos[i]],record[pos[j]]
            together = ((a!=-2)&(b!=-2)).sum(axis=1)
            valid = (a>=0)&(b>=0)
            decided = valid.sum(axis=1)
            assert together.min()>=6
            d[name+'_assigned'] = decided/together
            d[name+'_conditional'] = (((a==b)&valid).sum(axis=1)+1)/(decided+2)
        if role!='test':
            truth = META.identity.loc[keys].to_numpy()
            d['same'] = truth[i]==truth[j]
        frames.append(d)
    return pd.concat(frames,ignore_index=True)


def train(data,fields):
    model = make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500))
    weight = 100/data.groupby('group').group.transform('size').to_numpy()
    model.fit(data[fields],data.same,standardscaler__sample_weight=weight,logisticregression__sample_weight=weight)
    return model


def branch_scores(template,locations,pair,prob):
    result = template.copy()
    result['score'] = np.nan
    score = pd.Series(1-prob,index=pair.index)
    for name,g in pair.groupby('group'):
        part = result[result.group.eq(name)]
        for r in part.itertuples():
            member = locations[r.key]
            cut = g.a.isin(member)^g.b.isin(member)
            assert cut.sum()==r.removed
            result.at[r.Index,'score'] = score.loc[g.index[cut]].mean()
    assert result.score.notna().all()
    return result


def sensitivity(base,selected,pred):
    truth = META.identity.loc[base.index]
    ari = adjusted_rand_score(truth,base)
    changes = []
    for r in selected.itertuples():
        rev = pred.copy()
        rev[base.eq(r.group)] = r.group
        changes.append(adjusted_rand_score(truth,rev)-ari)
    return min(changes) if changes else 0.


def main():
    bases = cases()
    data = {}
    banks = Banks()
    for role,base in bases.items():
        data[role] = pairs(role,base,banks)
    assert set(META.identity.loc[bases['panel_a'].index]).isdisjoint(META.identity.loc[bases['panel_b'].index])
    assert set(META.identity.loc[bases['cal'].index]).isdisjoint(set(META.identity.loc[bases['panel_a'].index.union(bases['panel_b'].index)]))
    options = pd.read_csv(DRAW/'candidates.csv',dtype={'group':str})
    members = pd.read_csv(DRAW/'branch_members.csv')
    loc = {r:{k:pd.Index(v.image_id) for k,v in m.groupby('key')} for r,m in members.groupby('role')}
    thresholds,branch_tables,calibration,quality,scores = {},{},{},[],[]
    for donor in ROLES:
        thresholds[donor] = {}
        own = data[donor]
        for method,fields in FEATURES.items():
            oof = np.full(len(own),np.nan)
            for name,g in own.groupby('group'):
                other = own[own.group.ne(name)]
                oof[g.index] = train(other,fields).predict_proba(g[fields])[:,1]
            assert np.isfinite(oof).all()
            t = branch_scores(options[options.role.eq(donor)],loc[donor],own,oof)
            scores.append(t.assign(donor=donor,method=method,prediction='leave_cluster_out'))
            fitted = []
            for cut in CUTS:
                metrics,pred,chosen = evaluate(donor,bases[donor],t,loc[donor],'score',cut)
                keep_one_out = sensitivity(bases[donor],chosen,pred)
                fitted.append(dict(donor=donor,method=method,min_remaining_delta=keep_one_out,**metrics))
            calibration[donor,method] = fitted
            valid = [r for r in fitted if r['decisions']>=2 and r['wrong_removed']>=.8*r['removed'] and r['min_remaining_delta']>0]
            cut = max(valid,key=lambda r:(r['ari'],r['cut']))['cut'] if valid else None
            thresholds[donor][method] = cut
            model = train(own,fields)
            for role,d in data.items():
                prob = model.predict_proba(d[fields])[:,1]
                rank = None if role=='test' else average_precision_score(d.same,prob)
                quality.append(dict(donor=donor,role=role,method=method,pairs=len(d),ap=rank))
                t = branch_scores(options[options.role.eq(role)],loc[role],d,prob)
                branch_tables[donor,method,role] = t
                scores.append(t.assign(donor=donor,method=method,prediction='fit'))
    pd.concat(scores,ignore_index=True).to_csv(DEST/'scores.csv.gz',index=False)
    pd.DataFrame(quality).to_csv(DEST/'pair_quality.csv',index=False)
    pd.DataFrame([x for records in calibration.values() for x in records]).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    records,moves,edges = [],[],[]
    for role,base in bases.items():
        result = pd.DataFrame({'planned':base})
        parent_groups = base.groupby(base).groups
        for method in FEATURES:
            for source in ('diagnostic','calibrated'):
                selected = []
                by_donor = {}
                for donor in ROLES:
                    cut = thresholds[donor][method] if source=='calibrated' else .8
                    metrics,pred,choices = evaluate(role,base,branch_tables[donor,method,role],loc[role],'score',cut)
                    by_donor[donor] = choices
                    if role in ROLES and role!=donor:
                        selected.append(('crossfit',choices))
                shared = set.intersection(*(set(df.key) for df in by_donor.values()))
                original = options[options.role.eq(role)]
                selected.append(('consensus',original[original.key.isin(shared)]))
                for style,chosen in selected:
                    pred = base.copy()
                    for r in chosen.itertuples():
                        keys = loc[role][r.key]
                        pred.loc[keys] = str(r.group)+'_presnost121'
                        rest = parent_groups[r.group].difference(keys)
                        edges.extend(dict(role=role,method=method,source=source,style=style,key=r.key,
                                          a=min(a,b),b=max(a,b),correct=None if role=='test' else META.identity.at[a]!=META.identity.at[b])
                                     for a in keys for b in rest)
                    report = audit(base.to_numpy(),pred.to_numpy(),None if role=='test' else META.identity.loc[base.index].to_numpy())
                    assert report['added']==0 and report['removed']==chosen.removed.sum()
                    if role!='test':
                        report['base_ari'] = adjusted_rand_score(META.identity.loc[base.index],base)
                        report['delta'] = report['ari']-report['base_ari']
                        assert report['wrong_removed']==chosen.correct.sum()
                    tag = dict(role=role,method=method,source=source,style=style)
                    records.append(dict(**tag,decisions=len(chosen),**report))
                    moves.append(chosen.assign(**tag))
                    result[method+'_'+source+'_'+style] = pred
        result.to_csv(DEST/f'{role}_predictions.csv')
    stats = pd.DataFrame(records)
    decisions = pd.concat(moves,ignore_index=True)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    decisions.to_csv(DEST/'decisions.csv',index=False)
    pd.DataFrame(edges,columns=['role','method','source','style','key','a','b','correct']).to_csv(DEST/'removed_pairs.csv.gz',index=False)
    results = stats[stats.method.eq('full') & stats.source.eq('calibrated')]
    known = results[results['style'].eq('consensus') & results.role.ne('test')].set_index('role')
    cross = results[results['style'].eq('crossfit')]
    selected = decisions[decisions.method.eq('full') & decisions.source.eq('calibrated')]
    good = selected[selected['style'].eq('crossfit') & selected.correct.ge(.9*selected.removed)]
    test = selected[selected.role.eq('test')]
    approved = (len(test)>0 and len(good)>0 and cross.delta.min()>0 and (cross.wrong_removed>=.8*cross.removed).all()
                and known.at['mixed','delta']>0 and known.delta.min()>=0 and test.removed.max()<=good.removed.max())
    if approved:
        src = PANEL/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(src).set_index('image_id').loc[pred.index,'cluster'].equals(pred.planned)
        export(src,{'LynxID2025':pred.full_calibrated_consensus},DEST,filename='rysi_deleni_podle_ocekavane_presnosti_rezu.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(approved),test_splits=len(test),
                                                     crossfit_min_delta=float(cross.delta.min())),indent=2)+'\n')
    print(results.to_string(index=False),thresholds,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
