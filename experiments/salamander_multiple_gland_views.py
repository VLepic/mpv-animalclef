"""Cross-view group proposals supported by two different photographic pairs."""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_cross_view_groups as groups
from experiments import salamander_gland_texture as tex
from experiments import salamander_gland_texture_eval as texture_eval
from experiments import salamander_same_day_glands as calendar
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.turtle_parent import evaluate

DEST = OUT/'103_salamander_multiple_gland_views'


def within_view(ids,rows,spots):
    base = pd.Series([f'single_{key}' for key in ids],index=ids)
    for view in ('top','right'):
        part = ids[META.loc[ids].orientation.eq(view)]
        pos = rows.index.get_indexer(part)
        assert np.min(pos)>=0
        _,labels = connected_components(spots[np.ix_(pos,pos)]>=48,directed=False)
        base.loc[part] = [f'{view}_{k}' for k in labels]
    return base


def evidence(frame,base,rows,spots):
    sizes = base.value_counts()
    covered = groups.coverage(base,rows,spots)[48]
    f = frame.assign(left=frame.top.map(base),right_group=frame.right.map(base))
    f = f[f.left.isin(covered)&f.right_group.isin(covered)&(f.left.map(sizes).gt(1)|f.right_group.map(sizes).gt(1))]
    proposals = []
    for (left,right),g in f.groupby(['left','right_group']):
        if len(g)<2:
            continue
        x,y = np.triu_indices(len(g),1)
        top,side,scores = g.top.to_numpy(),g.right.to_numpy(),g.score.to_numpy()
        valid = ((sizes[left]==1)|(top[x]!=top[y]))&((sizes[right]==1)|(side[x]!=side[y]))
        if not valid.any():
            continue
        x,y = x[valid],y[valid]
        td,sd = g.top_day.to_numpy(),g.side_day.to_numpy()
        day = ((td[x]!='')&(td[y]!='')&(td[x]!=td[y]))|((sd[x]!='')&(sd[y]!='')&(sd[x]!=sd[y]))
        values = np.minimum(scores[x],scores[y])
        label = META.loc[base.index].identity
        known = label.notna().all()
        counts_a = label.loc[base[base.eq(left)].index].value_counts() if known else None
        counts_b = label.loc[base[base.eq(right)].index].value_counts() if known else None
        true = int(counts_a.mul(counts_b,fill_value=0).sum()) if known else None
        matched = sorted(set(counts_a.index)&set(counts_b.index)) if known else []
        for method,keep in [('two',np.ones(len(values),bool)),('two_days',day)]:
            if not keep.any():
                continue
            best = np.flatnonzero(keep)[np.argmax(values[keep])]
            i,j=x[best],y[best]
            proposals.append(dict(left=left,right=right,top1=top[i],side1=side[i],top2=top[j],side2=side[j],
                                  score=values[best],method=method,added=sizes[left]*sizes[right],correct=true,
                                  animals='|'.join(matched),size_left=sizes[left],size_right=sizes[right]))
    return pd.DataFrame(proposals,columns=['left','right','top1','side1','top2','side2','score','method','added',
                                           'correct','animals','size_left','size_right'])


def mutual_best(frame):
    best = frame.groupby('left').score.rank(ascending=False,method='max').eq(1)&frame.groupby('right').score.rank(ascending=False,method='max').eq(1)
    return frame[best].sort_values('score',ascending=False)


def cut(frame):
    if frame.empty:
        return None
    ranked = mutual_best(frame)
    seen = set()
    points = []
    for row in ranked.itertuples():
        if row.animals:
            seen.update(row.animals.split('|'))
        points.append(len(seen))
    good = (ranked.correct.cumsum()>=.95*ranked.added.cumsum()) & (np.array(points)>=3)
    good &= ~ranked.score.duplicated(keep='last')
    return float(ranked.loc[good,'score'].min()) if good.any() else None


def audit(base,ranked,rule):
    pred = base.copy()
    choices = ranked.iloc[:0] if rule is None else ranked[ranked.score.ge(rule)]
    for row in choices.itertuples():
        keep,drop = (row.left,row.right) if row.size_left>=row.size_right else (row.right,row.left)
        pred.loc[base.eq(drop)] = keep
    return pred,choices


def main():
    keys = tex.roles()
    _,bases = calendar.panels()
    originals = list(bases)
    for k in range(2):
        role = f'panel{k}'
        with np.load(OUT/'77_salamander_density'/f'{role}_density.npz') as data:
            bases[role] = {'density':pd.Series(data['base'].astype(str),index=pd.Index(data['image_id'],name='image_id'))}
    plans = {'original':('fit','cal',originals),'panel0':('panel0_s0','panel0_s1',['panel1','test']),
             'panel1':('panel1_s0','panel1_s1',['panel0','test'])}
    original_cuts = pd.read_csv(tex.DEST/'calibration.csv').query("method=='joint'").set_index('pool').cut
    rows,spots,_ = load()
    tables = {r:pd.read_csv(tex.DEST/f'{r}_pairs.csv.gz') for r in keys}
    qualities,results,accepted,inventory,allpairs = [],[],[],[],[]
    for pool,(fit,cal,roles) in plans.items():
        cols = texture_eval.SPECS['joint']
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(tables[fit][cols],tables[fit].same)
        def extract(role,base):
            f = tables[role]
            return evidence(f.assign(score=model.predict_proba(f[cols])[:,1],top_day=f.top.map(META.date).fillna(''),
                                     side_day=f.right.map(META.date).fillna('')),base,rows,spots)
        base = within_view(keys[cal],rows,spots)
        candidates = extract(cal,base)
        inventory.append(candidates.assign(pool=pool,role='cal',parent='within_view'))
        rules = {}
        for method in ('two','two_days'):
            possible = candidates[candidates.method.eq(method)]
            ranked = mutual_best(possible)
            for calibration,rule in [('group',cut(possible)),('image',original_cuts[pool])]:
                pred,edges = audit(base,ranked,rule)
                rules[method,calibration] = rule
                qualities.append(dict(pool=pool,method=method,calibration=calibration,cut=rule,proposals=len(possible),
                                      possible_positive=int(possible.correct.gt(0).sum()),mutual=len(ranked),
                                      groups=len(edges),correct=int(edges.correct.sum()),added=int(edges.added.sum()),
                                      top5_right=int(ranked.head(5).correct.sum()),top5_added=int(ranked.head(5).added.sum())))
        for role in roles:
            for parent,base in bases[role].items():
                candidates = extract(role,base)
                inventory.append(candidates.assign(pool=pool,role=role,parent=parent))
                predictions = pd.DataFrame({'before':base})
                for (method,calibration),rule in rules.items():
                    ranked = mutual_best(candidates[candidates.method.eq(method)])
                    pred,edges = audit(base,ranked,rule)
                    predictions[f'{method}_{calibration}'] = pred
                    tag = dict(pool=pool,role=role,parent=parent,method=method,calibration=calibration)
                    accepted.append(edges.assign(**tag))
                    a,b = np.triu_indices(len(base),1)
                    mask = (base.values[a]!=base.values[b])&(pred.values[a]==pred.values[b])
                    new = pd.DataFrame({'a':base.index[a[mask]],'b':base.index[b[mask]]})
                    new['correct'] = np.nan if role=='test' else new.a.map(META.identity).eq(new.b.map(META.identity))
                    allpairs.append(new.assign(**tag))
                    truth = None if role=='test' else META.loc[base.index].identity
                    stats = evaluate(role,0,base,pred,truth)
                    results.append(dict(**tag,joins=len(edges),**stats))
                predictions.to_csv(DEST/f'{pool}_{role}_{parent}_predictions.csv')
    pd.DataFrame(qualities).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(inventory,ignore_index=True).to_csv(DEST/'proposals.csv.gz',index=False)
    pd.concat(accepted,ignore_index=True).to_csv(DEST/'selected_groups.csv',index=False)
    pd.concat(allpairs,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)


if __name__ == '__main__':
    main()
