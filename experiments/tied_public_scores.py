"""Replay the actual queue order and evaluate rounded ties against complementary labels."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.graphs import META, OUT
from experiments.lynx_combined_ari import ari
from experiments.species_mean_ari import pairs, read


DEST = OUT/'179_tied_public_scores'
STEPS = (75,84,107,135,146,172)
BASE = ('original','original','original','original')
TAXON = {75:0,172:0,84:1,135:1,107:2,146:2}


class Panel:
    def __init__(self, truth, labels):
        assert truth.index.is_unique and truth.notna().all()
        self.ids = truth.index
        self.names = set(truth.to_numpy())
        self.y = pd.factorize(truth)[0]
        self.predictions = {}
        self.cells = {}
        self.equivalent = {}
        self.full = {}
        for name, series in labels.items():
            val = series.loc[truth.index]
            assert val.notna().all()
            codes = pd.factorize(val)[0]
            self.predictions[name] = codes
            self.cells[name] = np.unique(np.column_stack((self.y,codes)),axis=0,return_inverse=True)[1]
            self.equivalent[name] = hashlib.sha256(codes.astype('<i4').tobytes()).hexdigest()[:20]
            self.full[name] = float(adjusted_rand_score(truth,val))
        replay = self.scores(np.ones(len(truth),bool))
        for name in labels:
            assert np.isclose(replay[name],self.full[name],atol=1e-12)

    def scores(self, mask):
        t = pairs(self.y[mask])
        n = int(mask.sum())
        assert n >= 2
        return {key:float(ari([n,t,pairs(codes[mask]),pairs(self.cells[key][mask])]))
                for key,codes in self.predictions.items()}

    def split(self, mode, fraction, rng):
        units = self.y if mode=='animals' else np.arange(len(self.y))
        unique = np.unique(units)
        take = rng.choice(unique,round(len(unique)*fraction),replace=False)
        return np.isin(units,take)


def equivalent(a,b):
    if set(a.index)!=set(b.index):
        return False
    return np.array_equal(pd.factorize(a)[0],pd.factorize(b.loc[a.index])[0])


def cases(number):
    letter = 'ab'[number]
    turtle = OUT/'172_turtle_stable_head_merges'
    pre = read(turtle/f'animals_{letter}_before_season_predictions.csv')
    post = read(turtle/f'animals_{letter}_after_season_predictions.csv')
    original = read(OUT/f'169_turtle_cross_side_transfer/animals_{letter}/groups.csv')
    assert equivalent(original.before_season,pre.before) and equivalent(original.after_season,post.before)
    t = Panel(META.identity.loc[pre.index],dict(original=pre.before,season=post.before,
                                              head=pre.fixed_one_day,season_head=post.fixed_one_day))
    lynx = read(OUT/f'116_lynx_geometry_transfer/panel_{letter}_bases.csv')
    adapted = read(OUT/f'135_lynx_masked_miew/panel_{letter}_predictions.csv')
    assert equivalent(lynx.planned,adapted.before)
    l = Panel(META.identity.loc[lynx.index],dict(original=lynx.parent,fur=lynx.planned,body=adapted.adapted))
    folder = OUT/'148_salamander_joint_ari'
    pattern = read(folder/f'new{number}_pattern63.csv')
    density = read(folder/f'new{number}_density107.csv')
    prev = read(OUT/f'142_salamander_full_parent/new{number}_stages.csv')
    assert equivalent(prev.pattern63,pattern.before) and equivalent(prev.density107,density.before)
    s = Panel(META.identity.loc[pattern.index],dict(original=pattern.before,density=density.before,
                                                    spots=pattern.after,density_spots=density.after))
    role = ('cal','holdout')[number]
    folder = OUT/'90_lizard_recaptures'
    hsu = pd.read_csv(folder/f'{role}_predictions.csv').set_index('image_id').hsu
    truth = pd.read_csv(folder/'photos.csv').set_index('image_id').identity.loc[hsu.index]
    return (t,l,s,Panel(truth,dict(original=hsu)))


def change(number, parent):
    slot = TAXON[number]
    result = list(parent)
    labels = {75:'season',84:'fur',107:'density',135:'body',
              146:'density_spots' if parent[2]=='density' else 'spots',
              172:'season_head' if parent[0]=='season' else 'head'}
    result[slot] = labels[number]
    return tuple(result)


def score(state, table):
    return sum(table[k][p] for k,p in enumerate(state))/4


def fingerprint(state, panels):
    return tuple(panels[k].equivalent[p] for k,p in enumerate(state))


def compose_ties(best, tied, supported, fingerprint_state):
    final = list(best)
    last = {}
    for number, parent, candidate in tied:
        slot = TAXON[number]
        source, target = parent[slot], candidate[slot]
        if source != best[slot] or fingerprint_state(slot,target)==fingerprint_state(slot,source):
            continue
        if supported(slot,source,target):
            final[slot] = target
            last[slot] = number
    return tuple(final), sorted(last.values(),key=STEPS.index)


def replay(pub, private, panels, other, detail):
    best = BASE
    history = {fingerprint(best,panels)}
    tied = []
    raw = lambda state: score(state,pub)
    displayed = lambda state: int(np.rint(raw(state)*100000))
    for number in STEPS:
        trial = change(number,best)
        delta = displayed(trial)-displayed(best)
        history.add(fingerprint(trial,panels))
        if delta>0:
            best=trial
        elif delta==0:
            tied.append((number,best,trial))
    rows = []
    for mode, peers in [('latest_tie',()),('positive_other_panel',(other,)),
                        ('positive_both_panels',(other,panels))]:
        def supported(slot, source, candidate):
            return all(sample[slot].full[candidate]>sample[slot].full[source]+1e-12 for sample in peers)
        final, ops = compose_ties(best,tied,supported,lambda k,p:panels[k].equivalent[p])
        ops = [str(n) for n in ops]
        sig = fingerprint(final,panels)
        rows.append(dict(**detail,rule=mode,strict='|'.join(best),end='|'.join(final),selected=','.join(ops),
                         ties=len(tied),changed=sig!=fingerprint(best,panels),new=sig not in history,
                         public_units=displayed(final)-displayed(best),strict_private=score(best,private),
                         private_delta=score(final,private)-score(best,private)))
    return rows


def run():
    data = [cases(i) for i in range(2)]
    checks = []
    for species,(one,two) in enumerate(zip(*data,strict=True)):
        overlap = one.names&two.names
        assert not overlap and set(one.ids).isdisjoint(two.ids)
        checks.append(dict(species=('turtle','lynx','salamander','lizard')[species],photos_a=len(one.ids),photos_b=len(two.ids),
                           animals_a=len(one.names),animals_b=len(two.names),shared_animals=len(overlap)))
    pd.DataFrame(checks).to_csv(DEST/'cohorts.csv',index=False)
    rows=[]
    for cohort,panels in enumerate(data):
        for scheme in ('photos','animals'):
            for fraction in (.25,.50):
                seed=int.from_bytes(hashlib.sha256(f'179/{cohort}/{scheme}/{fraction}'.encode()).digest()[:4],'big')
                rng=np.random.default_rng(seed)
                for i in range(512):
                    masks=[panel.split(scheme,fraction,rng) for panel in panels]
                    pub=[panel.scores(mask) for panel,mask in zip(panels,masks,strict=True)]
                    private=[panel.scores(~mask) for panel,mask in zip(panels,masks,strict=True)]
                    detail=dict(cohort='AB'[cohort],split=scheme,fraction=fraction,draw=i)
                    rows.extend(replay(pub,private,panels,data[1-cohort],detail))
    details=pd.DataFrame(rows)
    details.to_csv(DEST/'draws.csv.gz',index=False)
    totals=[]
    for group,frame in details.groupby(['cohort','split','fraction','rule']):
        for kind,g in [('changed',frame[frame.changed]),('unseen',frame[frame.new])]:
            vals=g.private_delta
            totals.append(dict(zip(['cohort','split','fraction','rule'],group,strict=True),kind=kind,trials=len(frame),
                               selected=len(g),positive=int((vals>1e-12).sum()),zero=int((vals.abs()<=1e-12).sum()),
                               negative=int((vals< -1e-12).sum()),median=vals.median(),mean=vals.mean(),
                               new_public_gain=int((g.public_units>0).sum()),new_public_loss=int((g.public_units<0).sum())))
    pd.DataFrame(totals).to_csv(DEST/'summary.csv',index=False)
    eligible=details[details.changed]
    flags=eligible.assign(positive=eligible.private_delta>1e-12,negative=eligible.private_delta< -1e-12)
    flags.groupby(['rule','selected']).agg(draws=('selected','size'),gains=('positive','sum'),
        losses=('negative','sum'),delta_mean=('private_delta','mean')).to_csv(DEST/'choices.csv')
    print(pd.DataFrame(totals).query("rule=='positive_other_panel' and kind=='unseen'").to_string(index=False),flush=True)


if __name__=='__main__':
    run()
