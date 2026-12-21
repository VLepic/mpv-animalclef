"""Transfer the frozen 129 ensemble and subtract merges already proposed by 92."""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.run_hsu_lizard import article_edges,article_partition
from experiments import lizard_alignment_features as alignment
from experiments import lizard_population_geometry as geometry
from experiments import lizard_population_spots as spots
from experiments.competition_graph import export
from experiments.lizard_alignment_eval import variants
from experiments.lizard_belly_eval import archive_partition,options
from experiments.lizard_dense_belly import OUT,PANELS,sources
from experiments.lizard_new_recaptures import DEST,NEW
from experiments.lizard_recapture_evaluate import feature_evidence,masks_for,measure,leave_one_out
from experiments.lizard_recapture_texture import predict

ENSEMBLE = OUT/'129_lizard_independent_alignment'
RARE = OUT/'92_lizard_texture'


def rare_groups(frame,ids,ix,base):
    a,b = ix.T
    weights = np.zeros((len(ids),len(ids)))
    weights[a,b] = weights[b,a] = frame.aliked_rarity
    which = np.flatnonzero(frame.aliked_geometry.ge(8)&~frame.hsu_pair)
    possibilities = []
    for k in which:
        i,j = ix[k]
        other = (base!=base[i])&(base!=base[j])
        margin = weights[i,j]/(4+max(weights[i,other].max(),weights[j,other].max()))
        possibilities.append(dict(index=k,rarity=weights[i,j],ratio=margin))
    rules = json.loads((RARE/'rules.json').read_text())
    assert rules['rare_points']['corr'] is None
    opts = pd.DataFrame(possibilities,columns=['index','rarity','ratio'])
    return predict(rules['rare_points'],opts,frame,base,ix)


def new_groups(role,ids,*,source=DEST):
    folder = source/role
    masks = masks_for(role,ids)
    ix = np.column_stack(np.triu_indices(len(ids),1))
    with np.load(folder/'aliked_matches.npz') as raw:
        assert np.array_equal(raw['image_ids'],ids) and np.array_equal(raw['pairs'],ix)
        evidence = feature_evidence(raw,masks)
        aliked = raw['counts']
    with np.load(folder/'sift_matches.npz') as raw:
        assert np.array_equal(raw['image_ids'],ids) and np.array_equal(raw['pairs'],ix)
        sift = raw['counts']
    frame = pd.DataFrame({'aliked':aliked,'sift':sift,'aliked_geometry':evidence[:,0],'aliked_rarity':evidence[:,1]})
    base = article_partition(len(ids),ix,article_edges(frame.aliked,frame.sift).to_numpy())
    frame['hsu_pair'] = base[ix[:,0]]==base[ix[:,1]]
    rare = rare_groups(frame,ids,ix,base)
    return pd.Series(base,index=ids),rare


def population(role):
    photos = pd.read_csv(DEST/'photos.csv')
    ids = pd.Index(photos.loc[photos.role.eq(role),'image_id'])
    folder = DEST/'population'
    folder.mkdir(exist_ok=True)
    spots.prepare(role,folder,ids)
    spots.votes(role,folder)
    geometry.run(role,folder)


def run():
    fit = pd.read_csv(ENSEMBLE/'fit_pairs.csv.gz',dtype={'a':str,'b':str})
    columns = next(cols for name,cols,mask in variants(fit) if name=='combined')
    training = sources('fit').identity
    same = training.loc[fit.a].to_numpy()==training.loc[fit.b].to_numpy()
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(np.log1p(fit[columns]),same)
    cut = json.loads((ENSEMBLE/'rules.json').read_text())['combined']
    photos = pd.read_csv(DEST/'photos.csv').set_index('image_id')
    stats,changes,merges = [],[],[]
    for role in ('cal','holdout','test',*NEW):
        if role in NEW:
            data = photos[photos.role.eq(role)]
            ids = data.index
            base,rare = new_groups(role,ids)
            truth = data.identity
            p = DEST
        else:
            data = sources(role)
            ids,base = data.index,data.hsu
            truth = None if role=='test' else data.identity
            p = ENSEMBLE
            rare = pd.read_csv(RARE/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[ids,'rare_points'].to_numpy()
            if role!='test':
                frame = pd.read_csv(PANELS/f'{role}_evidence.csv.gz',dtype={'left':str,'right':str})
                ix = np.column_stack(np.triu_indices(len(ids),1))
                replay = rare_groups(frame,ids,ix,base.to_numpy())
                assert np.array_equal(rare[:,None]==rare,replay[:,None]==replay)
        frame = pd.read_csv(p/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        frame['score'] = model.predict_proba(np.log1p(frame[columns]))[:,1]
        proposed = options(frame[['a','b','score']],base,truth)
        accepted = proposed[proposed.score.ge(cut)]
        raw,pred = base.copy(),base.copy()
        pairs = np.column_stack(np.triu_indices(len(base),1))
        diagnostics = frame.set_index(['a','b'])
        for r in accepted.itertuples():
            first,second = np.flatnonzero(base.eq(r.one)),np.flatnonzero(base.eq(r.two))
            raw.iloc[second] = r.one
            overlap = (rare[first,None]==rare[second]).any()
            keep = not overlap
            if keep:
                pred.iloc[second] = r.one
            merges.append(dict(role=role,one=r.one,two=r.two,score=r.score,size=r.size,correct=r.correct,retained=keep))
            for i in first:
                for j in second:
                    a,b = sorted((i,j))
                    evidence = diagnostics.loc[(ids[a],ids[b])]
                    changes.append(dict(role=role,a=ids[a],b=ids[b],one=r.one,two=r.two,retained=keep,
                                      correct=None if truth is None else truth.iloc[a]==truth.iloc[b],
                                      animal=None if truth is None else truth.iloc[a],sift=evidence.sift_inliers,
                                      aliked=evidence.aliked_inliers))
        if role not in NEW:
            recorded = pd.read_csv(p/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[ids,'combined']
            assert np.array_equal(raw.to_numpy(),recorded.to_numpy())
        output = pd.DataFrame({'before':base,'rare92':rare,'combined':raw,'extra':pred})
        output.to_csv(DEST/f'{role}_predictions.csv')
        for method in ('rare92','combined','extra'):
            new = output[method].to_numpy()
            q = measure(base.to_numpy(),new,pairs,None if truth is None else truth.to_numpy())
            if truth is not None:
                q.update(leave_one_out(base.to_numpy(),new,truth.to_numpy()))
            stats.append(dict(role=role,method=method,**q))
        if role=='test':
            contest = output.copy()
    results = pd.DataFrame(stats)
    results.to_csv(DEST/'evaluation.csv',index=False)
    edges = pd.DataFrame(changes)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    choices = pd.DataFrame(merges)
    choices.to_csv(DEST/'merges.csv',index=False)
    strong = choices[choices.role.isin(NEW)&choices.retained&choices.correct.eq(choices['size'])]
    test = choices[choices.role.eq('test')&choices.retained]
    good = edges[edges.role.isin(NEW)&edges.retained&edges.correct.eq(True)]
    analog = good[good.sift.ge(4)&good.aliked.eq(0)]
    held = results[results.method.eq('extra')&results.role.isin(NEW)]
    history = archive_partition(contest.index,contest.before.to_numpy(),contest.extra)
    history.to_csv(DEST/'history.csv',index=False)
    history_target = pd.read_csv(DEST/'history_candidate.csv',dtype={'image_id':str}).set_index('image_id')
    assert history_target.index.equals(contest.index) and history_target.candidate.equals(contest.extra)
    scored = pd.read_csv(DEST/'kaggle_history.csv').query("status=='COMPLETE'")
    assert len(scored)>0 and scored.different.notna().all()
    largest = int(strong['size'].max()) if len(strong) else 0
    size = int(test['size'].max()) if len(test) else 0
    ok = (len(held)==2 and held.delta.min()>0 and held.good.sum()>=.95*held.added.sum() and good.animal.nunique()>=3
          and analog.animal.nunique()>=2 and 0<size<=largest and scored.different.min()>0)
    if ok:
        parent = OUT/'63_salamander_pattern/autonomous.csv'
        original = pd.read_csv(parent,dtype=str).set_index('image_id').loc[contest.index,'cluster']
        assert np.array_equal(contest.before.to_numpy()[:,None]==contest.before.to_numpy(),original.to_numpy()[:,None]==original.to_numpy())
        updated = contest.extra.map(original.groupby(contest.before).first())
        updated.index = updated.index.astype(int)
        export(parent,{'TexasHornedLizards':updated},DEST,filename='jesteri_doplnkova_shoda_sift_a_brisnich_skvrn.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(ok),test_moves=len(test),largest_test=size,largest_fresh_verified=largest,
        new_correct=int(held.good.sum()),new_added=int(held.added.sum()),beneficiaries=int(good.animal.nunique()),
        sift_only_beneficiaries=int(analog.animal.nunique())),indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['population','features','evaluate'])
    parser.add_argument('role',choices=NEW,nargs='?')
    cmd = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if cmd.stage=='evaluate':
        run()
    elif cmd.stage=='population':
        population(cmd.role)
    else:
        alignment.run(cmd.role,population_folder=DEST/'population',match_folder=DEST/cmd.role,destination=DEST)
