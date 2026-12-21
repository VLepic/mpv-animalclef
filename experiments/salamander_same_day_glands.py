"""Cross-view gland matches among genuinely co-dated photographs, with dates held out."""
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_cross_view_groups as groups
from experiments import salamander_gland_registration as reg
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_gland_evaluate import merge, reciprocal
from experiments.turtle_parent import evaluate

DEST = OUT/'100_salamander_same_day_glands'


def dates(rows):
    observed = rows.date.dropna()
    splitter = GroupKFold(n_splits=3,shuffle=True,random_state=69)
    folds = {}
    for number,(_,valid) in enumerate(splitter.split(observed,groups=observed)):
        folds.update(dict.fromkeys(observed.iloc[valid],number))
    return folds


def panels():
    keys,bases = reg.splits()
    parents = {role:{'parent':v} for role,v in bases.items()}
    for role in ('other','additional','full'):
        frame = pd.read_csv(groups.DEST/f'{role}_bases.csv',dtype=str).set_index('image_id')
        frame.index = frame.index.astype(int)
        parents[role] = dict(frame.items())
        keys[role] = frame.index
    return keys,parents


def cutoff(votes):
    if votes.empty:
        return None
    ranked = votes.sort_values('score',ascending=False)
    correct = ranked.same.eq(True)
    ids = ranked.top.map(META.identity)
    first_id = correct.copy()
    first_id.loc[correct] = ~ids[correct].duplicated()
    first_day = correct.copy()
    first_day.loc[correct] = ~ranked.loc[correct,'day'].duplicated()
    ok = (correct.cumsum()>=.95*np.arange(1,len(votes)+1)) & first_id.cumsum().ge(3) & first_day.cumsum().ge(2)
    ok &= ~ranked.score.duplicated(keep='last')
    return float(ranked.loc[ok,'score'].min()) if ok.any() else None


def one_model(fit,cal,evaluations,method,columns):
    def usable(rows):
        return rows.loc[rows.valid.eq(1)].copy() if method=='dots' else rows.copy()
    fit = usable(fit)
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
    model.fit(fit[columns],fit.same)
    def score(frame):
        frame = usable(frame)
        frame['score'] = model.predict_proba(frame[columns])[:,1] if len(frame) else np.array([])
        return frame
    c = reciprocal(score(cal))
    rule = cutoff(c)
    accepted = c.iloc[:0] if rule is None else c[c.score.ge(rule)]
    config = dict(rule=rule,train=len(fit),train_positives=int(fit.same.sum()),cal_reciprocal=len(c),
                  accepted=len(accepted),right=int(accepted.same.sum()),identities=accepted.top.map(META.identity).nunique(),
                  days=accepted.day.nunique())
    return config,{role:reciprocal(score(frame)).assign(method=method) for role,frame in evaluations.items()}


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    keys,parents = panels()
    rows,spots,_ = load()
    folds = dates(rows)
    reg.build(keys,DEST,same_day=True)
    fit_ids = keys['fit']
    training = {f'fit_fold{k}':fit_ids[~META.loc[fit_ids].date.map(folds).eq(k)] for k in range(3)}
    reg.build(training,DEST)
    data = {}
    for role in keys:
        d = pd.read_csv(DEST/f'{role}_pairs.csv.gz')
        d['day'] = d.top.map(META.date)
        assert d.day.notna().all() and d.day.eq(d.right.map(META.date)).all()
        d['fold'] = d.day.map(folds)
        data[role] = d
    configs,votes = [],[]
    for k in range(3):
        fit = pd.read_csv(DEST/f'fit_fold{k}_pairs.csv.gz')
        fit = pd.concat([fit,data['fit'][data['fit'].fold.ne(k)]],ignore_index=True).drop_duplicates(['top','right'])
        cal = data['cal'][data['cal'].fold.ne(k)]
        evaluations = {role:data[role][data[role].fold.eq(k)] for role in parents}
        excluded = set(day for day,fold in folds.items() if fold==k)
        assert not excluded.intersection(pd.concat([fit.top,fit.right,cal.top,cal.right]).map(META.date).dropna())
        for method,columns in [('global',['global_score']),('dots',reg.GEOMETRY),('combined',reg.GEOMETRY+['global_score'])]:
            cfg,ballots = one_model(fit,cal,evaluations,method,columns)
            configs.append(dict(fold=k,method=method,**cfg))
            for role,b in ballots.items():
                b['accepted'] = False if cfg['rule'] is None else b.score.ge(cfg['rule'])
                votes.append(b.assign(role=role))
    all_votes = pd.concat(votes,ignore_index=True)
    all_votes.to_csv(DEST/'votes.csv.gz',index=False)
    pd.DataFrame(configs).to_csv(DEST/'calibration.csv',index=False)
    reports,pairs,links = [],[],[]
    for role,bases in parents.items():
        ballots = {}
        for method in ('global','dots','combined'):
            ballots[method] = all_votes[all_votes.role.eq(role)&all_votes.method.eq(method)&all_votes.accepted]
        ballots['both'] = ballots['combined'].merge(ballots['dots'][['top','right']],on=['top','right'],validate='one_to_one')
        for parent,base in bases.items():
            covered = groups.coverage(base,rows,spots)[48]
            truth = None if role=='test' else META.loc[base.index].identity
            predictions = pd.DataFrame({'before':base})
            for method,ballot in ballots.items():
                eligible = ballot[ballot.top.map(base).isin(covered)&ballot.right.map(base).isin(covered)]
                pred = merge(base,eligible,0.,'groups')
                predictions[method] = pred
                stats = evaluate(role,0,base,pred,truth)
                reports.append(dict(parent=parent,method=method,all_day_pairs=len(data[role]),accepted=len(ballot),
                                    direct_right=None if truth is None else int(ballot.same.sum()),**stats))
                a,b = np.triu_indices(len(base),1)
                new = (base.values[a]!=base.values[b]) & (pred.values[a]==pred.values[b])
                add = pd.DataFrame({'a':base.index[a[new]],'b':base.index[b[new]]})
                add['correct'] = np.nan if truth is None else truth.values[a[new]]==truth.values[b[new]]
                pairs.append(add.assign(role=role,parent=parent,method=method))
                made = eligible[eligible.top.map(base).ne(eligible.right.map(base)) & eligible.top.map(pred).eq(eligible.right.map(pred))]
                links.append(made[['top','right','score','same','day','fold']].assign(role=role,parent=parent,method=method))
            predictions.to_csv(DEST/f'{role}_{parent}_predictions.csv')
    pd.DataFrame(reports).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(links,ignore_index=True).to_csv(DEST/'direct_links.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)


if __name__ == '__main__':
    run()
