"""Transfer fixed within-day turtle merges to fresh photographs and individuals."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments import turtle_reciprocal_body as body
from experiments.competition_graph import export
from experiments.turtle_day_panels import DEST
from experiments.turtle_scute_eval import BIG, options, truth

NEW = ('fresh_days','other_animals')
SEASON = body.OUT/'75_turtle_unseen_seasons'
STAGES = ('before_season','after_season')


def panels():
    files = {role:SEASON/f'{role}_groups.csv' for role in ('2019_20','2021_22','common','test')}
    files['sparse'] = body.OUT/'76_turtle_sparse/sparse_groups.csv'
    files['bouts'] = body.OUT/'95_turtle_capture_bouts/groups.csv'
    for role in ('full','half_a','half_b'):
        files[role] = body.OUT/'97_turtle_small_cross_year'/role/'groups.csv'
    files['cal'] = body.SCUTES/'calibration_parent/groups.csv'
    files.update({r:body.DEST/r/'groups.csv' for r in body.NEW})
    files.update({r:DEST/r/'groups.csv' for r in NEW})
    groups = {}
    for role,path in files.items():
        d = pd.read_csv(path,dtype=str).set_index('image_id')
        d.index = d.index.astype(int)
        groups[role] = d.rename(columns={'base':'before_season','independent':'after_season'}).loc[:,list(STAGES)]
        assert groups[role].index.is_unique and groups[role].notna().all().all()
    return groups


def main():
    meta,_ = body.sources()
    groups = panels()
    ids = pd.Index(sorted(set().union(*(set(d.index) for d in groups.values()))))
    banks = body.vectors(ids)
    fit = pd.read_csv(body.SCUTES/'fit_pairs.csv.gz')
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(fit[body.FIELDS],truth(meta,fit))
    cut = json.loads((body.DEST/'thresholds.json').read_text())['union']
    reference = pd.read_csv(body.DEST/'evaluation.csv').query("method=='union'").set_index(['role','stage'])
    old_edges = pd.read_csv(body.DEST/'added_pairs.csv').query("method=='union'")
    reports,merges,links,effects = [],[],[],[]
    competition = {}
    for role,d in groups.items():
        pairs = body.candidates(d.index,ids,banks)
        pairs['score'] = model.predict_proba(pairs[body.FIELDS])[:,1]
        dates = meta.loc[d.index,'date']
        assert dates.notna().all()
        for stage,base in d.items():
            opts = options(pairs,base,None if role=='test' else meta)
            raw = opts[opts.score.ge(cut)].copy()
            if (role,stage) in reference.index:
                previous = reference.loc[(role,stage)]
                assert len(raw)==previous.moves and raw['size'].sum()==previous.added
            unique_dates = dates.groupby(base).agg(['nunique','first'])
            one_day = unique_dates['first'].where(unique_dates['nunique'].eq(1))
            chosen = raw[raw.one.map(one_day).eq(raw.two.map(one_day))]
            pred,stats,changed,sensitivity = body.apply(base,chosen,meta,role)
            assert all(edge['same_day'] for edge in changed)
            if (role,stage) in reference.index:
                subset = old_edges[old_edges.role.eq(role)&old_edges.stage.eq(stage)]
                kept = subset[subset.groupby(['one','two']).same_day.transform('all')]
                assert {(v['a'],v['b']) for v in changed}==set(kept[['a','b']].itertuples(index=False,name=None))
            reports.append(dict(role=role,stage=stage,original_moves=len(raw),moves=len(chosen),**stats))
            for name,rows in ((links,changed),(effects,sensitivity)):
                name.extend(dict(role=role,stage=stage,**row) for row in rows)
            merges.append(raw.assign(role=role,stage=stage,one_day=raw.index.isin(chosen.index)))
            if role=='test':
                competition[stage] = (base,pred)
    full,edges,choices = pd.DataFrame(reports),pd.DataFrame(links),pd.concat(merges,ignore_index=True)
    full.to_csv(DEST/'evaluation.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    choices.to_csv(DEST/'proposals.csv.gz',index=False)
    pd.DataFrame(effects).to_csv(DEST/'sensitivity.csv',index=False)
    earlier = [*BIG,*body.NEW]
    distinct = pd.Index([i for r in [*earlier,*NEW] for i in groups[r].index])
    assert distinct.is_unique
    decisions = []
    for stage in STAGES:
        scope = full[full.stage.eq(stage)].set_index('role')
        new = scope.loc[list(NEW)]
        seven = scope.loc[earlier]
        accepted = choices[choices.stage.eq(stage)&choices.one_day]
        exact = accepted[accepted.role.isin(NEW)&accepted.correct.eq(accepted['size'])]
        contest = accepted[accepted.role.eq('test')]
        size = int(contest['size'].max()) if len(contest) else 0
        supported = int(exact['size'].max()) if len(exact) else 0
        valid = (new.min_remaining.min()>0 and new.delta.min()>0 and new.added.min()>0 and
                 (new.correct_added>=.90*new.added).all() and new.beneficiaries.min()>=3 and
                 seven.correct_added.sum()>=.95*seven.added.sum() and seven.delta.min()>=0 and 0<size<=supported)
        decisions.append(dict(stage=stage,qualifies=bool(valid),seven_correct=int(seven.correct_added.sum()),
                              seven_added=int(seven.added.sum()),largest_test=size,largest_fresh_verified=supported))
        if valid:
            src = SEASON/'zelvy_slouceni_podle_vzhledu_a_data.csv' if stage=='after_season' else body.OUT/'63_salamander_pattern/autonomous.csv'
            base,pred = competition[stage]
            assert pd.read_csv(src).set_index('image_id').loc[base.index,'cluster'].equals(base)
            name = 'zelvy_shoda_tela_v_ramci_jednoho_dne.csv' if stage=='before_season' else 'zelvy_sezonni_a_telesna_shoda_v_ramci_dne.csv'
            export(src,{'SeaTurtleID2022':pred},DEST/stage,filename=name)
    (DEST/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
