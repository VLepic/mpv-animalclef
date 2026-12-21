"""Replay frozen rival gates in the independent and mixed 176 populations."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import lizard_geometric_rivals as rivals
from experiments.lizard_recapture_evaluate import leave_one_out, measure

DEST = rivals.DEST
POP = rivals.OUT/'176_lizard_unused_recaptures'
RULE_DIGEST = 'bd43585249dd88c259656038bd1bb2c1441b59709f09d97b6a6b2f8c3d53a1a0'
KEYS = ['a','b','score','geometry','new92','rival_a','rival_b','margin_a','margin_b','margin','correct','animal']


def incremental(role, direct, options, parent, truth, params):
    branch='texture132'
    sels=options[rivals.select(options,branch,'margin_only',params)&options.new92]
    raw=direct[rivals.select(direct,branch,'margin_only',params)&direct.new92]
    return report(role,branch,'margin_only_new92',raw,direct,sels,parent,truth)


def group_diagnostics(role, direct, options, parent, params):
    included = rivals.select(direct,'texture132','margin_only',params) & direct.new92
    all_pairs = direct.groupby(['one','two']).agg(measured=('a','size'),weakest_margin=('margin','min'),
                                                   all_spatial=('spatial','all'))
    accepted = options[['one','two']].assign(reciprocal=True)
    groups = parent.value_counts()
    out = direct.loc[included,['a','b','one','two','correct','margin']].join(all_pairs,on=['one','two'])
    out = out.merge(accepted,on=['one','two'],how='left')
    out['visits_one'] = out.one.map(groups)
    out['visits_two'] = out.two.map(groups)
    out['full_coverage'] = out.measured.eq(out.visits_one*out.visits_two)
    out['reciprocal'] = out.reciprocal.eq(True)
    out['role'] = role
    return out


def report(role,branch,method,raw,direct,selected,parent,truth):
    pred=parent.replace(dict(zip(selected.two,selected.one)))
    assert pred.nunique()==parent.nunique()-len(selected)
    additions=direct.merge(selected[['one','two','size']],on=['one','two'],validate='many_to_one')
    assert len(additions)==selected['size'].sum()
    evidence=pd.concat([additions[KEYS+['size']].assign(level='group'),raw[KEYS].assign(level='direct')])
    evidence=evidence.assign(role=role,branch=branch,method=method)
    known=truth.dropna() if truth is not None else pd.Series(dtype=str)
    summary=dict(role=role,branch=branch,method=method,photos=len(parent),known_photos=len(known),
                 direct=len(raw),direct_known=raw.correct.notna().sum(),direct_correct=raw.correct.sum(),
                 groups=len(selected),pairs=len(additions),known=additions.correct.notna().sum(),correct=additions.correct.sum())
    if len(known):
        base,after,y=parent.loc[known.index].to_numpy(),pred.loc[known.index].to_numpy(),known.to_numpy()
        indices=np.column_stack(np.triu_indices(len(y),1))
        metrics=measure(base,after,indices,y)
        assert metrics['added']==summary['known'] and metrics['good']==summary['correct']
        summary.update(base_ari=adjusted_rand_score(y,base),ari=metrics['ari'],delta=metrics['delta'],**leave_one_out(base,after,y))
    return summary,evidence,pred


def reserve_subset(row,edges,parent,pred,truth):
    subsets=[('verified_codes',truth.isin(['c865','c993'])),('other_codes',~truth.isin(['c865','c993']))]
    results=[]
    for cohort,mask in subsets:
        ids=truth.index[mask]
        assert len(ids)==(9 if cohort=='verified_codes' else 79)
        take=edges[edges.a.isin(ids)&edges.b.isin(ids)]
        direct=take[take.level=='direct']
        grouped=take[take.level=='group']
        before=parent.loc[ids].to_numpy()
        y=truth.loc[ids].to_numpy()
        ix=np.column_stack(np.triu_indices(len(y),1))
        stat=measure(before,pred.loc[ids].to_numpy(),ix,y)
        assert stat['good']==grouped.correct.sum() and stat['added']==len(grouped)
        results.append(dict(cohort=cohort,role=row['role'],branch=row['branch'],method=row['method'],photos=len(ids),
                            direct=len(direct),direct_correct=int(direct.correct.sum()),pairs=len(grouped),
                            correct=int(grouped.correct.sum()),base_ari=adjusted_rand_score(y,before),ari=stat['ari'],delta=stat['delta']))
    return results


def frozen():
    path=DEST/'rules.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==RULE_DIGEST
    return json.loads(path.read_text())


def archived_decomposition():
    params=frozen()
    models=rivals.models()
    stats,rows=[],[]
    for role in ['cal','holdout',*rivals.NEW,'test']:
        links,archive,_,truth=rivals.evidence(role,models)
        direct,opts=rivals.proposals(links,archive.before,None,'texture132')
        direct=direct.assign(spatial=direct.geometry.ne('neither'))
        row,edges,pred=incremental(role,direct,opts,archive.before,truth,params)
        stats.append(row)
        rows.append(edges)
        if role=='test':
            compare_archive(archive, pred)
    pd.DataFrame(stats).to_csv(DEST/'previous_increment.csv',index=False)
    pd.concat(rows,ignore_index=True).to_csv(DEST/'previous_increment_pairs.csv.gz',index=False)


def compare_archive(archive,pred):
    recorded=pd.read_csv(rivals.FRESH/'kaggle_history.csv').query("status=='COMPLETE'")
    previous=pd.read_csv(rivals.FRESH/'history_candidate.csv',dtype={'image_id':str}).set_index('image_id')
    a,b=np.triu_indices(len(pred),1)
    prior=previous.candidate.loc[pred.index].to_numpy()
    now=pred.to_numpy()
    distance=int(((prior[a]==prior[b])!=(now[a]==now[b])).sum())
    local=rivals.archive_partition(pred.index,archive.before.to_numpy(),pred).set_index('ref')
    rows=[]
    for r in recorded.itertuples():
        lower=abs(distance-int(r.different))
        if r.ref in local.index:
            exact=int(local.at[r.ref,'different_from_candidate'])
            assert local.at[r.ref,'sha256']==r.sha256 and lower<=exact
            lower=exact
            source='exact_local'
        else:
            exact=None
            source='triangle_with_130'
        rows.append(dict(ref=r.ref,prior_distance=int(r.different),from_130=distance,exact=exact,lower_bound=lower,source=source))
    pd.DataFrame(rows).to_csv(DEST/'increment_history.csv',index=False)


def transfer(stage):
    reserve=stage=='reserve'
    params=frozen()
    models=rivals.models()
    meta=pd.read_csv(POP/'photos.csv',dtype={'image_id':str})
    stats,checks,changes,subsets,diagnostics=[],[],[],[],[]
    known_images=set(meta.loc[meta.identity.notna(),'image_id'])
    models_176={'combined129':'combined129','extra130':'extra129','texture132':'rank132'}
    roles={'reserve':('other176',),'natural':('natural176',),'transfer':('natural176','texas176')}[stage]
    for role in roles:
        archive=pd.read_csv(POP/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id')
        meta_role=meta[meta.role.eq(role)].set_index('image_id')
        assert archive.index.is_unique and set(archive.index)==set(meta_role.index)
        truth=meta_role.identity.loc[archive.index]
        base=archive.before
        geo=rivals.read_pairs(POP/f'{role}_pairs.csv.gz').dropna(subset=['separate'])
        tex=rivals.read_pairs(POP/'rank132'/f'{role}_pairs.csv.gz').query('usable_texture')
        links=rivals.score_links(models,geo,tex,archive,truth)
        for branch in rivals.BRANCHES:
            direct,opts=rivals.proposals(links,base,None,branch)
            direct=direct.assign(spatial=direct.geometry.ne('neither'))
            for method in ('original','mutual','calibrated','margin_only'):
                enabled=method in ('original','mutual') or params['cuts'][branch][method] is not None
                raw=direct[rivals.select(direct,branch,method,params)] if enabled else direct.iloc[:0]
                picked=opts[rivals.select(opts,branch,method,params)] if enabled else opts.iloc[:0]
                row,edges,pred=report(role,branch,method,raw,direct,picked,base,truth)
                if reserve:
                    subsets.extend(reserve_subset(row,edges,base,pred,truth))
                if method=='original':
                    col=models_176[branch]
                    expect=archive[col].to_numpy()
                    now=pred.to_numpy()
                    diff=int(np.count_nonzero(np.triu((now[:,None]==now)!=(expect[:,None]==expect),1)))
                    assert diff==0,(role,branch,diff)
                    checks.append(dict(role=role,branch=branch,different_pairs=diff))
                stats.append(row)
                changes.append(edges)
            if branch=='texture132':
                diagnostics.append(group_diagnostics(role,direct,opts,base,params))
                row,edges,pred=incremental(role,direct,opts,base,truth,params)
                if reserve:
                    subsets.extend(reserve_subset(row,edges,base,pred,truth))
                stats.append(row)
                changes.append(edges)
    metrics=pd.DataFrame(stats)
    evidence=pd.concat(changes,ignore_index=True)
    left=evidence.a.isin(known_images)
    right=evidence.b.isin(known_images)
    evidence['cross_species']=left ^ right
    evidence['two_contest']=(~left) & (~right)
    assert not evidence[evidence.level.eq('group') & evidence.cross_species].correct.notna().any()
    keys=['role','branch','method']
    mixed=evidence[evidence.level=='group'].groupby(keys)[['cross_species','two_contest']].sum()
    metrics=metrics.join(mixed,on=keys).fillna({'cross_species':0,'two_contest':0})
    assert (metrics.known+metrics.cross_species+metrics.two_contest==metrics.pairs).all()
    name = stage
    pd.concat(diagnostics,ignore_index=True).to_csv(DEST/f'{name}_group_diagnostics.csv',index=False)
    metrics.to_csv(DEST/f'{name}_evaluation.csv',index=False)
    evidence.to_csv(DEST/f'{name}_evidence.csv.gz',index=False)
    pd.DataFrame(checks).to_csv(DEST/f'{name}_reproduction.csv',index=False)
    if reserve:
        pd.DataFrame(subsets).to_csv(DEST/'reserve_subsets.csv',index=False)
        return
    if stage=='natural':
        return
    x=metrics[(metrics.branch=='texture132')&(metrics.method=='margin_only_new92')].set_index('role')
    full=x.loc['natural176']
    analogous=evidence.query("role=='natural176' and method=='margin_only_new92' and level=='group' and geometry=='aliked_only' and size==1")
    passed=bool(full['delta']>0 and x.loc['texas176','delta']>=0 and x.loc['texas176','cross_species']==0 and full['known']>0 and
                full['correct']>=.95*full['known'] and analogous.correct.eq(True).any())
    (DEST/'transfer_decision.json').write_text(json.dumps(dict(increment_passed=passed,analogues=len(analogous),
          correct_analogues=int(analogous.correct.sum()),correct_animals=int(analogous[analogous.correct.eq(True)].animal.nunique()),
          rules_sha256=RULE_DIGEST),indent=2)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['previous','transfer','reserve','natural'])
    stage=parser.parse_args().stage
    if stage=='previous':
        archived_decomposition()
    else:
        transfer(stage)
