"""Verify late cross-year associations using earlier graph stages and seasonal alternatives."""
import numpy as np
import pandas as pd

from experiments import graphs
from experiments.turtle_historical_identity import sources, SEASONS, SPARSE
from experiments.turtle_parent import evaluate

DEST = graphs.OUT/'96_turtle_cross_year_split'
BOUTS = graphs.OUT/'95_turtle_capture_bouts'


def mean_closest(sim,a,b):
    pair = sim[np.ix_(a,b)]
    return min(pair.max(axis=1).mean(),pair.max(axis=0).mean())


def compare_role(role,base,meta,banks,hardnet,visual,calendar,destination=DEST):
    rows = meta.loc[base.index]
    units = rows.assign(group=base).groupby(['group','year']).indices
    by_group = {}
    for (name,year),loc in units.items():
        by_group.setdefault(name,[]).append((year,loc))
    pos = meta.index.get_indexer(base.index)
    sims = {name:(banks[name][pos] @ banks[name][pos].T).cpu().numpy() for name in ('miew','adapted')}
    predictions = {name:base.copy() for name in ('before_lora','image_calendar','alternative')}
    report = []
    for group,parts in by_group.items():
        if len(parts)!=2:
            continue
        (year1,one),(year2,two) = parts
        def cross_count(labels):
            return int((labels[one,None]==labels[two]).sum())
        from_old = cross_count(hardnet)
        from_image = cross_count(visual)
        from_calendar = cross_count(calendar)
        target = {name:mean_closest(sim,one,two) for name,sim in sims.items()}
        rivals = []
        for loc,other_year in ((one,year2),(two,year1)):
            count = 0
            for (name,year),candidate in units.items():
                if name==group or year!=other_year:
                    continue
                if all(mean_closest(sim,loc,candidate)>target[model] for model,sim in sims.items()):
                    count += 1
            rivals.append(count)
        raw = from_old==0
        both = raw and from_image==0 and from_calendar==0
        selections = [raw,both,both and min(rivals)>0]
        for key,selected in zip(predictions,selections,strict=True):
            if selected:
                predictions[key].iloc[two] = f'{group}_rok96_{year2}'
        truth = rows.identity.to_numpy()
        report.append(dict(role=role,group=group,first_year=year1,second_year=year2,
                           first_images=len(one),second_images=len(two),removed=len(one)*len(two),
                           wrong=int((truth[one,None]!=truth[two]).sum()) if role!='test' else None,
                           from_hardnet=from_old,from_image=from_image,from_calendar=from_calendar,
                           first_rivals=rivals[0],second_rivals=rivals[1],
                           **dict(zip(predictions,selections,strict=True))))
    output = pd.DataFrame({'before':base,**predictions})
    output.to_csv(destination/(role+'_predictions.csv'))
    truth = None if role=='test' else rows.identity
    stats = []
    for name,pred in predictions.items():
        info = evaluate(role,0,base,pred,truth)
        assert info['added']==0
        stats.append(dict(method=name,**info))
    return report,stats


def main():
    meta,banks,panels = sources()
    panels['bouts'] = pd.read_csv(BOUTS/'groups.csv',dtype={'independent':str}).set_index('image_id').independent
    audits,results = [],[]
    for role,base in panels.items():
        if role=='common':
            # The correction in 60 uses the non-LoRA HardNet partition as input.
            raw = pd.read_csv(graphs.ROOT/'experiments/post40/turtles/holdout_groups.csv').set_index('image_id')
            hardnet = raw.loc[base.index,'hardnet'].to_numpy()
        else:
            folder = SPARSE if role=='sparse' else (BOUTS if role=='bouts' else SEASONS)
            path = folder/('parent.csv' if role=='bouts' else role+'_parent.csv')
            hardnet = pd.read_csv(path).set_index('image_id').loc[base.index,'hardnet2'].to_numpy()
        folder = SPARSE if role=='sparse' else (BOUTS if role=='bouts' else SEASONS)
        with np.load(folder/(role+'_season.npz')) as data:
            idx = pd.Index(data['image_id']).get_indexer(base.index)
            assert (idx>=0).all()
            visual,calendar = data['image'][idx],data['calendar'][idx]
        audit,stats = compare_role(role,base,meta,banks,hardnet,visual,calendar)
        audits.extend(audit)
        results.extend(stats)
    pd.DataFrame(audits).to_csv(DEST/'decisions.csv',index=False)
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)


if __name__ == '__main__':
    main()
