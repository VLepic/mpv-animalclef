"""Evaluate dense gland texture on three identity-disjoint train/evaluation designs."""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_cross_view_groups as groups
from experiments import salamander_gland_registration as reg
from experiments import salamander_gland_texture as tex
from experiments import salamander_same_day_glands as calendar
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_gland_evaluate import reciprocal, threshold, merge
from experiments.turtle_parent import evaluate

DEST = tex.DEST
SPECS = {'control':reg.GEOMETRY+['global_score'],'texture':tex.FEATURES,
         'joint':reg.GEOMETRY+['global_score']+tex.FEATURES}


def read_old(name):
    if name.startswith('panel'):
        name = name.replace('_s','_r0_')
        folder = OUT/'101_salamander_gland_crossfit'
    else:
        folder = reg.DEST if name in ('fit','cal','common','extra','test') else groups.DEST
    return pd.read_csv(folder/f'{name}_pairs.csv.gz')


def vote_models(pool,fitname,calname,roles,tables):
    metrics,ballots,configs = [],{},[]
    for method,columns in {**SPECS,'old':SPECS['control']}.items():
        def table(role):
            frame = read_old(role) if method=='old' else tables[role]
            return frame[frame.folds.eq(2)] if method=='texture' else frame
        fit,cal = table(fitname),table(calname)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
        model.fit(fit[columns],fit.same)
        def score(t):
            return t.assign(score=model.predict_proba(t[columns])[:,1])
        ranked = score(cal)
        cut = threshold(ranked)
        v = reciprocal(ranked)
        good = v.iloc[:0] if cut is None else v[v.score.ge(cut)]
        configs.append(dict(pool=pool,method=method,fit=len(fit),fit_true=int(fit.same.sum()),cal=len(cal),
                            cal_true=int(cal.same.sum()),cut=cut,accepted=len(good),right=int(good.same.sum())))
        for role in roles:
            f = score(table(role))
            r = reciprocal(f)
            accepted = r.iloc[:0] if cut is None else r[r.score.ge(cut)]
            ballots[role,method] = accepted
            metrics.append(dict(pool=pool,role=role,method=method,candidates=len(f),reciprocal=len(r),accepted=len(accepted),
                                ap=None if role=='test' else average_precision_score(f.same,f.score),
                                direct_right=None if role=='test' else int(accepted.same.sum())))
    for role in roles:
        for comparison in ('texture','old'):
            ballots[role,'joint_'+comparison] = ballots[role,'joint'].merge(ballots[role,comparison][['top','right']],
                                                                         on=['top','right'],validate='one_to_one')
    return metrics,ballots,configs


def main():
    keys,bases = calendar.panels()
    originals = list(bases)
    for k in range(2):
        name = f'panel{k}'
        with np.load(OUT/'77_salamander_density'/f'{name}_density.npz') as data:
            ids = pd.Index(data['image_id'],name='image_id')
            bases[name] = {'density':pd.Series(data['base'].astype(str),index=ids)}
    keys = tex.roles()
    frames = {role:pd.read_csv(DEST/f'{role}_pairs.csv.gz') for role in keys}
    assignments = {'original':('fit','cal',originals),
                   'panel0':('panel0_s0','panel0_s1',['panel1','test']),
                   'panel1':('panel1_s0','panel1_s1',['panel0','test'])}
    scores,configs,votes,decisions = [],[],[],{}
    for pool,(fit,cal,roles) in assignments.items():
        fit_ids,cal_ids = (set(META.loc[keys[r]].identity) for r in (fit,cal))
        assert fit_ids.isdisjoint(cal_ids)
        for r in roles:
            if r!='test':
                assert (fit_ids|cal_ids).isdisjoint(META.loc[keys[r]].identity)
        quality,ballots,rules = vote_models(pool,fit,cal,roles,frames)
        scores.extend(quality)
        configs.extend(rules)
        for (role,method),ballot in ballots.items():
            decisions[pool,role,method] = ballot
            votes.append(ballot[['top','right','score','same']].assign(pool=pool,role=role,method=method))
    pd.DataFrame(configs).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(scores).to_csv(DEST/'model_metrics.csv',index=False)
    pd.concat(votes,ignore_index=True).to_csv(DEST/'votes.csv.gz',index=False)
    for method in ('joint','texture','joint_texture','joint_old'):
        a,b = (decisions[p,'test',method] for p in ('panel0','panel1'))
        joint = a[['top','right','score']].merge(b[['top','right','score']],on=['top','right'],suffixes=('_0','_1'))
        decisions['two_panels','test',method] = joint.assign(score=np.minimum(joint.score_0,joint.score_1))
    rows,spots,_ = load()
    metrics,links,pairs = [],[],[]
    for role,parents in bases.items():
        for parent,base in parents.items():
            covered = groups.coverage(base,rows,spots)[48]
            preds = pd.DataFrame({'before':base})
            for (pool,r,method),votes in decisions.items():
                if r!=role:
                    continue
                t = votes[votes.top.map(base).isin(covered)&votes.right.map(base).isin(covered)]
                pred = merge(base,t,0.,'groups')
                preds[f'{pool}_{method}'] = pred
                tag = dict(role=role,parent=parent,pool=pool,method=method)
                made = t[t.top.map(base).ne(t.right.map(base)) & t.top.map(pred).eq(t.right.map(pred))]
                links.append(made[['top','right','score']].assign(**tag))
                a,b = np.triu_indices(len(base),1)
                new = (base.values[a]!=base.values[b])&(pred.values[a]==pred.values[b])
                edges = pd.DataFrame({'a':base.index[a[new]],'b':base.index[b[new]]})
                edges['correct'] = np.nan if role=='test' else edges.a.map(META.identity).eq(edges.b.map(META.identity))
                pairs.append(edges.assign(**tag))
                for selection in (['all'] if role=='test' else ['all','unseen']):
                    subset = base.index if selection=='all' else base.index[~META.loc[base.index].known_in_gallery]
                    if not len(subset):
                        continue
                    truth = None if role=='test' else META.loc[subset].identity
                    stats = evaluate(role,0,base.loc[subset],pred.loc[subset],truth)
                    metrics.append(dict(selection=selection,votes=len(votes),**tag,**stats))
            preds.to_csv(DEST/f'{role}_{parent}_predictions.csv')
    pd.DataFrame(metrics).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(links,ignore_index=True).to_csv(DEST/'direct_links.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)
    retrieve = []
    for r,f in frames.items():
        for label,mask in [('old',f.by_dots|f.by_global),('texture',f.by_texture),('union',f.index.notna())]:
            g = f[mask]
            retrieve.append(dict(role=r,method=label,pairs=len(g),same=None if r=='test' else int(g.same.sum())))
    pd.DataFrame(retrieve).to_csv(DEST/'retrieval.csv',index=False)


if __name__ == '__main__':
    main()
