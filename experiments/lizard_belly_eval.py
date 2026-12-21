"""Measure dense ventral matches, calibrate group merges, and audit transfer."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.lizard_belly_registration import GEOMETRY,TEXTURE
from experiments.lizard_dense_belly import DEST,OUT,PANELS,ROLES,sources
from experiments.lizard_recapture_evaluate import measure,leave_one_out
from experiments.turtle_scute_eval import cutoff


METHODS = {'geometry':GEOMETRY,'geometry_with_ends':GEOMETRY,'belly':GEOMETRY+TEXTURE}


def eligible(p,method):
    return p.inliers.ge(4) if method=='geometry' else p.verified_ends.ge(1)&p.inliers.ge(4)


def options(data,labels,animals):
    p = data[['a','b','score']].copy()
    a,b = labels.loc[p.a].to_numpy(),labels.loc[p.b].to_numpy()
    p['one'],p['two'] = np.minimum(a,b),np.maximum(a,b)
    size = labels.value_counts()
    p = p[p.one.ne(p.two)]
    rows = p.groupby(['one','two']).score.agg(['min','size']).reset_index().rename(columns={'min':'score'})
    rows = rows[rows['size'].eq(rows.one.map(size)*rows.two.map(size))]
    bids = pd.concat([rows,rows.rename(columns={'one':'two','two':'one'})],ignore_index=True)
    top = bids[bids.score.eq(bids.groupby('one').score.transform('max'))]
    top = top[~top.one.duplicated(keep=False)].set_index('one').two
    rows = rows[rows.one.map(top).eq(rows.two)&rows.two.map(top).eq(rows.one)].copy()
    good,names = [],[]
    for r in rows.itertuples():
        if animals is None:
            good.append(None)
            names.append(())
            continue
        left,right = [animals[labels.eq(k)].to_numpy() for k in (r.one,r.two)]
        hits = left[:,None]==right
        good.append(int(hits.sum()))
        names.append(tuple(sorted(set(left[hits.any(axis=1)]))))
    return rows.assign(correct=good,animals=names)


def archive_partition(ids,base,pred):
    a,b = np.triu_indices(len(ids),1)
    results = []
    for path in OUT.parent.rglob('kaggle_result.json'):
        info = json.loads(path.read_text())
        ref = info.get('ref',info.get('submission_id'))
        sha = info.get('downloaded_sha256') or info.get('submission_sha256')
        if not ref or not sha or not str(info.get('status','')).upper().endswith('COMPLETE'):
            continue
        csvs = [path.parent/info['fileName']] if info.get('fileName') else sorted(path.parent.glob('*.csv'))
        for csv in csvs:
            if not csv.is_file() or hashlib.sha256(csv.read_bytes()).hexdigest()!=sha:
                continue
            df = pd.read_csv(csv,dtype=str)
            if set(df.columns)!={'image_id','cluster'} or not df.image_id.is_unique:
                continue
            old = df.set_index('image_id').loc[ids,'cluster'].to_numpy()
            current = pred.to_numpy()
            results.append(dict(ref=ref,sha256=sha,archived_pairs=int((old[a]==old[b]).sum()),
                                different_from_candidate=int(((old[a]==old[b])!=(current[a]==current[b])).sum()),
                                different_from_base=int(((old[a]==old[b])!=(base[a]==base[b])).sum())))
            break
    return pd.DataFrame(results)


def main():
    fit = None
    models,rules,metrics,ranked,changes,proposals = {},{},{},[],[],[]
    scores = []
    for role in ROLES:
        rows = sources(role)
        animals = rows.identity if role!='test' else None
        if animals is not None:
            if fit is None:
                fit = set(animals)
            else:
                assert fit.isdisjoint(animals)
                if role=='cal':
                    calibration_animals = set(animals)
                else:
                    assert calibration_animals.isdisjoint(animals)
        full = pd.read_csv(DEST/f'{role}_retrieval.csv.gz',dtype={'a':str,'b':str})
        d = pd.read_csv(DEST/f'{role}_registration.csv.gz',dtype={'a':str,'b':str})
        assert d[['a','b']].equals(full.loc[full.selected,['a','b']].reset_index(drop=True))
        pairs = np.column_stack(np.triu_indices(len(rows),1))
        assert np.array_equal(rows.index.to_numpy()[pairs],full[['a','b']].to_numpy())
        base = rows.hsu if role!='fit' else None
        output = pd.DataFrame({'before':base},index=rows.index)
        if animals is not None:
            actual = animals.loc[full.a].to_numpy()==animals.loc[full.b].to_numpy()
            ranked.append(dict(role=role,method='retrieval',pairs=len(full),positive=int(actual.sum()),
                               shortlisted=int((full.selected&actual).sum()),eligible_positive=int(actual.sum()),
                               ap=average_precision_score(actual,full[['forward','flipped']].max(axis=1))))
        for method,columns in METHODS.items():
            support = eligible(d,method)
            use = d[support].copy()
            if role=='fit':
                y = animals.loc[use.a].to_numpy()==animals.loc[use.b].to_numpy()
                models[method] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(use[columns],y)
            use['score'] = models[method].predict_proba(use[columns])[:,1]
            if animals is not None:
                all_scores = np.full(len(full),-1.)
                all_scores[np.flatnonzero(full.selected)[support]] = use.score
                ranked.append(dict(role=role,method=method,pairs=len(full),positive=int(actual.sum()),
                                   shortlisted=int((full.selected&actual).sum()),eligible_positive=int(actual[all_scores>=0].sum()),
                                   ap=average_precision_score(actual,all_scores)))
            if role=='fit':
                continue
            opts = options(use,base,animals)
            if role=='cal':
                rules[method] = cutoff(opts)
            chosen = opts[opts.score.ge(rules[method])] if rules[method] is not None else opts.iloc[:0]
            proposals.append(opts.assign(role=role,method=method,accepted=opts.index.isin(chosen.index)))
            pred = base.copy()
            for r in chosen.itertuples():
                pred.loc[base.eq(r.two)] = r.one
            result = measure(base.to_numpy(),pred.to_numpy(),pairs,None if animals is None else animals.to_numpy())
            assert result['removed']==0 and result['added']==chosen['size'].sum()
            if animals is not None:
                result.update(leave_one_out(base.to_numpy(),pred.to_numpy(),animals.to_numpy()))
            scores.append(dict(role=role,method=method,candidates=len(opts),moves=len(chosen),**result))
            output[method] = pred
            i,j = pairs.T
            added = (pred.to_numpy()[i]==pred.to_numpy()[j]) & (base.to_numpy()[i]!=base.to_numpy()[j])
            old = pd.read_csv(OUT/'92_lizard_texture'/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[rows.index,'rare_points'].to_numpy()
            changes.extend(dict(role=role,method=method,a=rows.index[l],b=rows.index[r],old92=old[l]==old[r],
                                correct=None if animals is None else animals.iloc[l]==animals.iloc[r]) for l,r in pairs[added])
        if role!='fit':
            output.to_csv(DEST/f'{role}_predictions.csv')
    pd.DataFrame(ranked).to_csv(DEST/'ranking.csv',index=False)
    results = pd.DataFrame(scores)
    results.to_csv(DEST/'evaluation.csv',index=False)
    all_options = pd.concat(proposals,ignore_index=True)
    all_options.to_csv(DEST/'proposals.csv.gz',index=False)
    pd.DataFrame(changes,columns=['role','method','a','b','old92','correct']).to_csv(DEST/'added_pairs.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    history = archive_partition(rows.index,base.to_numpy(),output.belly)
    history.to_csv(DEST/'history.csv',index=False)
    held = results[results.method.eq('belly')&results.role.eq('holdout')].iloc[0]
    accepted = all_options[all_options.method.eq('belly')&all_options.accepted]
    test = accepted[accepted.role.eq('test')]
    verified = accepted[accepted.role.eq('holdout') & accepted.correct.eq(accepted['size'])]
    new92 = sum(r['role']=='test' and r['method']=='belly' and not r['old92'] for r in changes)
    ok = (new92>0 and held.helped>=3 and held.good>=.95*held.added and held.min_delta>0
          and len(verified)>0 and test['size'].max()<=verified['size'].max() and
          len(history)>0 and history.different_from_candidate.min()>0)
    if ok:
        parent = OUT/'63_salamander_pattern/autonomous.csv'
        original = pd.read_csv(parent,dtype=str).set_index('image_id').loc[rows.index,'cluster']
        assert np.array_equal(base.to_numpy()[:,None]==base.to_numpy(),original.to_numpy()[:,None]==original.to_numpy())
        lookup = original.groupby(base).first()
        new = output.belly.map(lookup)
        new.index = new.index.astype(int)
        export(parent,{'TexasHornedLizards':new},DEST,filename='jesteri_slouceni_podle_huste_kresby_bricha.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(ok),test_moves=len(test),new_test_pairs_over_92=new92,
              largest_verified=int(verified['size'].max()) if len(verified) else 0),indent=2)+'\n')


if __name__=='__main__':
    main()
