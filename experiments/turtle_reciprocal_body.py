"""Transfer a calibrated appearance rule to newly rebuilt turtle baselines."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from experiments.competition_graph import export
from experiments.graphs import OUT
from experiments.pattern_clusters import audit
from experiments.turtle_reciprocal_panels import DEST, NEW
from experiments.turtle_scute_data import DEST as SCUTES, sources
from experiments.turtle_scute_eval import BIG, cutoff, options, truth

METHODS = ('union','reciprocal')
FIELDS = ['miew','lora']


def vectors(ids):
    banks = []
    for path,col in [(OUT/'62_reference_gallery/turtle/miew.npz','vectors'),(OUT/'60_species_lora/turtle/vectors.npz','adapted')]:
        with np.load(path) as raw:
            pos = pd.Index(raw['image_id'].astype(int)).get_indexer(ids)
            assert pos.min()>=0
            banks.append(normalize(raw[col][pos]))
    return banks


def candidates(keys,global_ids,banks):
    ids = keys.sort_values()
    pos = global_ids.get_indexer(ids)
    flags = []
    for bank in banks:
        x = bank[pos]
        sim = x@x.T
        np.fill_diagonal(sim,-np.inf)
        near = np.argsort(-sim,axis=1,kind='stable')[:,:12]
        mask = np.zeros_like(sim,dtype=bool)
        np.put_along_axis(mask,near,True,axis=1)
        flags.append(mask)
    one,two = flags
    a,b = np.where(np.triu(one|one.T|two|two.T,1))
    both = one[a,b]&one[b,a]&two[a,b]&two[b,a]
    d = pd.DataFrame({'a':ids[a],'b':ids[b],'reciprocal':both})
    for name,bank in zip(FIELDS,banks,strict=True):
        x = bank[pos]
        values = np.empty(len(a),'f')
        for i in range(0,len(a),1024):
            selection = slice(i,i+1024)
            values[selection] = np.einsum('ij,ij->i',x[a[selection]],x[b[selection]])
        d[name] = values
    return d


def apply(base,chosen,meta,role):
    pred = base.copy()
    members = base.groupby(base).groups
    t = None if role=='test' else meta.identity.loc[base.index]
    rows = []
    for r in chosen.itertuples():
        pred.loc[members[r.two]] = r.one
        for a in members[r.one]:
            for b in members[r.two]:
                rows.append(dict(one=r.one,two=r.two,a=min(a,b),b=max(a,b),correct=None if t is None else t.at[a]==t.at[b],
                                 same_day=meta.date.at[a]==meta.date.at[b],cross_year=meta.date.at[a][:4]!=meta.date.at[b][:4]))
    report = audit(base.to_numpy(),pred.to_numpy(),None if t is None else t.to_numpy())
    assert report['removed']==0 and report['added']==len(rows)==chosen['size'].sum()
    sensitivity = []
    if t is not None:
        original = adjusted_rand_score(t,base)
        report['base_ari'] = original
        report['delta'] = report['ari']-original
        for r in chosen.itertuples():
            rev = pred.copy()
            rev.loc[members[r.two]] = r.two
            sensitivity.append(dict(one=r.one,two=r.two,size=r.size,correct=r.correct,
                                    remaining_delta=adjusted_rand_score(t,rev)-original))
        report['min_remaining'] = min((v['remaining_delta'] for v in sensitivity),default=0.)
    return pred,report,rows,sensitivity


def main():
    meta,panels = sources()
    del panels['fit']
    panels['cal'] = pd.read_csv(SCUTES/'calibration_parent/groups.csv',dtype={'independent':str}).set_index('image_id').independent
    before = {}
    for role in NEW:
        data = pd.read_csv(DEST/role/'groups.csv',dtype=str).set_index('image_id')
        data.index = data.index.astype(int)
        panels[role],before[role] = data.after_season,data.before_season
    ids = pd.Index(sorted(set().union(*(set(base.index) for base in panels.values()))))
    banks = vectors(ids)
    fit = pd.read_csv(SCUTES/'fit_pairs.csv.gz')
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(fit[FIELDS],truth(meta,fit))
    # Confirm the learned score by replaying the complete earlier group rule and threshold.
    archive = pd.read_csv(SCUTES/'cal_pairs.csv.gz')
    control = options(archive.assign(score=model.predict_proba(archive[FIELDS])[:,1]),panels['cal'],meta)
    assert cutoff(control)==json.loads((SCUTES/'thresholds.json').read_text())['body']
    cuts,quality,links,effects,moves,replay = {},[],[],[],[],[]
    for role in ['cal',*[r for r in panels if r!='cal']]:
        frame = candidates(panels[role].index,ids,banks)
        frame['score'] = model.predict_proba(frame[FIELDS])[:,1]
        if role not in NEW:
            earlier = pd.read_csv(SCUTES/f'{role}_pairs.csv.gz').set_index(['a','b'])
            index = pd.MultiIndex.from_frame(frame[['a','b']])
            assert index.isin(earlier.index).all()
            error = float(np.max(np.abs(frame[FIELDS].to_numpy()-earlier.loc[index,FIELDS].to_numpy())))
            assert error<1.e-5
            replay.append(dict(role=role,body_only=len(index),earlier=len(earlier),maximum_cosine_error=error))
        stages = [('after_season',panels[role])]
        if role in NEW:
            stages.append(('before_season',before[role]))
        for stage,base in stages:
            output = pd.DataFrame({'before':base})
            for method in METHODS:
                used = frame[frame.reciprocal] if method=='reciprocal' else frame
                proposals = options(used,base,None if role=='test' else meta)
                if role=='cal':
                    cuts[method] = cutoff(proposals)
                cut = cuts[method]
                chosen = proposals[proposals.score.ge(cut)] if cut is not None else proposals.iloc[:0]
                pred,stats,changed,sensitivity = apply(base,chosen,meta,role)
                tag = dict(role=role,stage=stage,method=method)
                quality.append(dict(**tag,pairs=len(used),proposals=len(proposals),moves=len(chosen),**stats))
                moves.append(proposals.assign(**tag,accepted=proposals.index.isin(chosen.index)))
                links.extend(dict(**tag,**row) for row in changed)
                effects.extend(dict(**tag,**row) for row in sensitivity)
                output[method] = pred
            output.to_csv(DEST/f'{role}_{stage}_predictions.csv')
    pd.DataFrame(replay).to_csv(DEST/'shortlist_reproduction.csv',index=False)
    (DEST/'thresholds.json').write_text(json.dumps(cuts,indent=2)+'\n')
    full = pd.DataFrame(quality)
    edges = pd.DataFrame(links)
    choices = pd.concat(moves,ignore_index=True)
    full.to_csv(DEST/'evaluation.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    choices.to_csv(DEST/'proposals.csv.gz',index=False)
    pd.DataFrame(effects).to_csv(DEST/'sensitivity.csv',index=False)
    checked = [*BIG,*NEW]
    photo_ids = np.concatenate([panels[role].index for role in checked])
    assert len(set(photo_ids))==len(photo_ids)==3500
    decisions = []
    winning = None
    for method in ('reciprocal','union'):
        scope = full[full.method.eq(method)&full.stage.eq('after_season')].set_index('role')
        monitoring = scope.drop(index=['cal','test'])
        observed = edges[edges.method.eq(method)&edges.stage.eq('after_season')&edges.role.isin(checked)]
        assert not observed.duplicated(['a','b']).any()
        good = observed[observed.correct.eq(True)]
        animals = meta.identity.loc[good.a].nunique()
        accept = choices[choices.method.eq(method)&choices.stage.eq('after_season')&choices.accepted]
        verified = accept[accept.role.isin(checked)&accept.correct.eq(accept['size'])]
        proposed = accept[accept.role.eq('test')]
        valid = (len(proposed)>0 and len(verified)>0 and scope.loc[list(NEW),'delta'].min()>0 and
                 scope.loc[list(NEW),'min_remaining'].min()>0 and scope.loc[BIG,'delta'].gt(0).sum()>=3 and
                 monitoring.delta.min()>=0 and len(good)>=.8*len(observed) and animals>=5 and
                 proposed['size'].max()<=verified['size'].max())
        decisions.append(dict(method=method,qualifies=bool(valid),seven_correct=len(good),seven_added=len(observed),
                              animals=int(animals),test_moves=len(proposed),test_pairs=int(proposed['size'].sum()),
                              largest_verified=int(verified['size'].max()) if len(verified) else 0,
                              largest_test=int(proposed['size'].max()) if len(proposed) else 0))
        if valid and winning is None:
            winning = method
    if winning:
        src = OUT/'75_turtle_unseen_seasons/zelvy_slouceni_podle_vzhledu_a_data.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='4109255e8698488e728896a8c8b505450560a53254cd91a6f624ad22fa173737'
        pred = pd.read_csv(DEST/'test_after_season_predictions.csv').set_index('image_id')
        assert pd.read_csv(src).set_index('image_id').loc[pred.index,'cluster'].equals(pred.before)
        filename = 'zelvy_vzajemna_shoda_miewid_a_lora.csv' if winning=='reciprocal' else 'zelvy_slouceni_podle_miewid_a_lora.csv'
        export(src,{'SeaTurtleID2022':pred[winning]},DEST,filename=filename)
    (DEST/'decision.json').write_text(json.dumps(dict(selected=winning,variants=decisions),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
