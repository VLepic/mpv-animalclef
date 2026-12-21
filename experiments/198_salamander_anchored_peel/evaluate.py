"""Measure the exact ARI of each anchor-only cut on its full surrounding panel."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from experiments.graphs import META,OUT
from experiments.visual_recaptures_eval import panels,check_test
from source import DEST,Evidence,seed

MODES=('panel','open0','open1','group')
RULES=('calibrated','weaker','both','pixel_only')


def populations():
    for name,frame in panels('salamander'):
        if name=='test':check_test('salamander',frame)
        for col in frame:yield '187',name,str(col),frame[col].astype(str)
    folders=[('150',OUT/'150_salamander_density_stress','*_*.csv','cluster'),
             ('195',OUT/'195_salamander_physical_anchor_splits','physical_*.csv','density'),
             ('197',OUT/'197_salamander_anchored_large_groups/panels','enriched_*.csv','density')]
    for family,folder,pattern,col in folders:
        for path in sorted(folder.glob(pattern)):
            if not path.stem.rsplit('_',1)[-1].isdigit():continue
            yield family,path.stem,'HDBSCAN',pd.read_csv(path).set_index('image_id')[col].astype(str)


def impact(base,pred,truth):
    known=truth.notna().to_numpy()
    a,b=np.triu_indices(len(base),1)
    # Restrict the pair audit to changed predicted groups.
    changed=(base[a]==base[b])&(pred[a]!=pred[b])
    a,b=a[changed],b[changed]
    evals=known[a]&known[b]; y=truth.to_numpy()
    result=dict(removed=len(a),observed=int(evals.sum()),correct=int((evals&(y[a]!=y[b])).sum()),
                damaged=int((evals&(y[a]==y[b])).sum()))
    if known.any():
        start=adjusted_rand_score(truth[known],base[known])
        end=adjusted_rand_score(truth[known],pred[known])
        result.update(before=start,after=end,delta=end-start)
    return result,a,b


def simulate_panel(ev,family,panel,stage,base,collector):
    records,groups,edits,metrics=collector
    meta=META.loc[base.index]
    truth=meta.identity
    index=base.index
    parent=pd.factorize(base)[0]
    for mode in MODES:
        changed={r:parent.copy() for r in RULES}
        explored=0
        for g,ii in base.groupby(base,sort=False).groups.items():
            group=sorted(ii)
            if len(group)<3 or not meta.orientation.loc[group].eq('top').all():continue
            names,direct,conflict=ev.names(group,index,mode)
            if len(set(names.values()))!=2 or conflict:continue
            explored+=1
            withheld=tuple(sorted(set(truth.loc[group].dropna())|set(names.values())))
            primary,desc=ev.cut(group,names,direct,withheld)
            alternative,_=ev.cut(group,names,direct,withheld,expanded=False)
            choices={**primary,'pixel_only':alternative.get('calibrated',np.zeros(len(group),int))}
            info=dict(family=family,panel=panel,stage=stage,mode=mode,group=str(g),size=len(group),
                      known=truth.loc[group].notna().sum(),held_names=len(withheld),anchors=' '.join(map(str,sorted(names))),
                      named='|'.join(sorted(set(names.values()))),members=' '.join(map(str,group)))
            records.append({**info,**desc})
            pos=index.get_indexer(group)
            for rule in RULES:
                parts=choices.get(rule,np.zeros(len(group),int))
                updated=parent.copy()
                for code in np.unique(parts[parts>0]):
                    p=pos[parts==code];marker=len(index)+int(p.min());updated[p]=changed[rule][p]=marker
                result,a,b=impact(parent,updated,truth)
                groups.append(dict(**info,rule=rule,**result))
                for i,j in zip(a,b,strict=True):
                    x,y=truth.iloc[[i,j]]
                    edits.append(dict(family=family,panel=panel,stage=stage,mode=mode,group=g,rule=rule,a=index[i],b=index[j],
                            correct=bool(x!=y) if pd.notna(x) and pd.notna(y) else None))
        for rule,pred in changed.items():
            result,_,_=impact(parent,pred,truth)
            metrics.append(dict(family=family,panel=panel,stage=stage,mode=mode,rule=rule,conflicting=explored,
                                photos=len(index),known=truth.notna().sum(),**result))
        if mode=='panel' and panel=='test':
            pd.DataFrame({'before':parent,**changed},index=index).to_csv(DEST/f'test_{stage}_partitions.csv')


def natural():
    ev=Evidence();collector=([],[],[],[])
    for row in populations():
        simulate_panel(ev,*row,collector)
    for name,records in zip(('support.csv.gz','groups.csv.gz','removed.csv.gz','evaluation.csv'),collector,strict=True):
        pd.DataFrame(records).to_csv(DEST/name,index=False)
    g=pd.DataFrame(collector[1])
    print(g.query("panel=='test' and mode=='panel' and size==52")[['stage','rule','removed']].to_string(index=False),flush=True)


def stress():
    ev=Evidence()
    edges=pd.read_csv(OUT/'196_salamander_capture_alignment/transfer_input_edges.csv.gz').query("rule=='union' and labelled_ends==2")
    edges=edges[edges.a.isin(ev.ids)&edges.b.isin(ev.ids)]
    rows=[]
    for a,b in edges[['a','b']].itertuples(index=False,name=None):
        rows.extend([(a,b,META.at[a,'identity']),(b,a,META.at[b,'identity'])])
    pairs=pd.DataFrame(rows,columns=['query','ref','name']).drop_duplicates()
    bank=[]
    for name,f in panels('salamander'):
        if name in ('new0','new1'):
            bank.append((name+'_'+f['146'].astype(str)))
    bg=pd.concat(bank);assert bg.index.is_unique
    rng=np.random.default_rng(198)
    results=[];members=[];risk=[]
    for fold in range(5):
        withheld=tuple(sorted(n for n in ev.byname if seed(n)%5==fold))
        focal=pairs[pairs.name.isin(withheld)]
        for label in sorted(focal.name.unique()):
            q=focal[focal.name==label].sort_values(['query','ref']).iloc[0]
            alternatives=focal[focal.name!=label]
            if alternatives.empty:continue
            for regime in ('outsiders12','outsiders52','repeat12','dominant','dense52','two_repeats'):
                for draw in range(3):
                    other=alternatives.iloc[rng.integers(len(alternatives))]
                    qa,ra,qb,rb=map(int,(q['query'],q.ref,other['query'],other.ref))
                    a,b=q['name'],other['name']
                    rest_a=sorted(set(ev.ids[ev.byname[a]])-{qa,ra})
                    rest_b=sorted(set(ev.ids[ev.byname[b]])-{qb,rb})
                    if regime in ('repeat12','dominant','dense52','two_repeats') and not rest_a:continue
                    if regime=='dominant' and len(rest_a)<2:continue
                    if regime=='two_repeats' and not rest_b:continue
                    na={'outsiders12':0,'outsiders52':0,'repeat12':1,'dominant':min(6,len(rest_a)),
                        'dense52':min(6,len(rest_a)),'two_repeats':1}[regime]
                    nb=1 if regime=='two_repeats' else 0
                    size={'outsiders12':12,'outsiders52':52,'repeat12':12,'dominant':2*na+1,'dense52':52,'two_repeats':12}[regime]
                    extras=list(rng.choice(rest_a,na,replace=False))+list(rng.choice(rest_b,nb,replace=False))
                    # Disjoint identities across training and stress, including all distraction images.
                    distract=rng.choice([s for s in withheld if s not in (a,b)],size-2-na-nb,replace=False)
                    extras+=list(ev.ids[[rng.choice(ev.byname[s]) for s in distract]])
                    group=sorted(map(int,[qa,qb,*extras]))
                    background=bg.loc[~bg.index.isin([*group,ra,rb])]
                    choose=rng.choice(background.index,689-len(group),replace=False)
                    index=pd.Index([*choose,*group]); truth=META.identity.loc[index]
                    original=np.r_[pd.factorize(background.loc[choose])[0],np.full(len(group),99999)]
                    known,direct,conf=ev.names(group,index,'panel')
                    # Only the two pre-specified physical references are revealed in this stress episode.
                    assert META.at[ra,'identity']==a and META.at[rb,'identity']==b and not ({ra,rb}&set(index))
                    names={qa:a,qb:b}
                    primary,details=ev.cut(group,names,direct,withheld)
                    simple,_=ev.cut(group,names,direct,withheld,expanded=False)
                    primary['pixel_only']=simple.get('calibrated',np.zeros(len(group),int))
                    tag=dict(fold=fold,regime=regime,draw=draw,anchor=a,other=b,qa=qa,ra=ra,qb=qb,rb=rb,size=len(group),own_a=1+na,own_b=1+nb)
                    members.append(dict(**tag,members=' '.join(map(str,group)),**details))
                    for rule in RULES:
                        part=primary.get(rule,np.zeros(len(group),int))
                        changed=original.copy();changed[-len(group):]=99999+part
                        outcome,_,_=impact(original,changed,truth)
                        results.append(dict(**tag,rule=rule,**outcome))
    pd.DataFrame(results).to_csv(DEST/'stress.csv.gz',index=False)
    pd.DataFrame(members).to_csv(DEST/'stress_support.csv.gz',index=False)
    print(pd.DataFrame(results).query("rule=='calibrated'").groupby('regime').delta.agg(['count','mean','min','max']).to_string(),flush=True)


if __name__=='__main__':
    import sys
    {'natural':natural,'stress':stress}[sys.argv[1]]()
