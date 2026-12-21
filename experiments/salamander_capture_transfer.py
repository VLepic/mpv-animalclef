"""CPU-only open-gallery transfer of frozen same-capture salamander pair evidence."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.graphs import META,OUT
from experiments.visual_recaptures_eval import panels,check_test

DEST=OUT/'196_salamander_capture_alignment'
OLD=OUT/'194_visual_recaptures'
DATA=META[META.dataset.eq('SalamanderID2025')]
LABELS=DATA.loc[DATA.identity.notna(),'identity']
RULES=('old194','new196','all196','union')
METHODS=('direct','one_hop')


def stable(value):
    return hashlib.sha256(f'196/{value}'.encode()).digest()


def make_episodes():
    names=sorted(LABELS.unique(),key=lambda value:stable('population/'+value))
    rows=[]
    for number in (0,1):
        ids=names[number::2]
        order=sorted(ids,key=lambda value:stable('withhold/'+value))
        hidden=set(order[::2])
        for method in ('photos','dates'):
            panel=f'fresh_{number}_{method}'
            for identity,ser in LABELS[LABELS.isin(ids)].groupby(LABELS):
                idx=ser.index
                ref=set()
                if identity not in hidden:
                    if method=='photos' and len(idx)>=2:
                        seq=sorted(idx,key=lambda value:stable('photo/'+str(value)))
                        ref=set(seq[:len(seq)//2])
                    if method=='dates':
                        days=DATA.date.loc[idx].dropna()
                        dates=sorted(days.unique(),key=lambda value:stable(f'date/{identity}/{value}'))
                        if len(dates)>=2:
                            ref=set(days[days.isin(dates[:len(dates)//2])].index)
                for image_id in idx:
                    rows.append(dict(panel=panel,image_id=image_id,identity=identity,
                                     part='reference' if image_id in ref else 'query',
                                     intentionally_hidden=identity in hidden))
    episodes=pd.DataFrame(rows)
    for name,e in episodes.groupby('panel'):
        assert e.image_id.is_unique and e.part.nunique()==2
        if name.endswith('_dates'):
            q,r=[e[e.part==p].merge(DATA[['date']],left_on='image_id',right_index=True) for p in ('query','reference')]
            assert not set(zip(q.identity,q.date))&set(zip(r.identity,r.date))
    for mode in ('photos','dates'):
        a,b=[episodes.query("panel==@k").identity for k in (f'fresh_0_{mode}',f'fresh_1_{mode}')]
        assert set(a).isdisjoint(b)
    return episodes


def strict_edges(path):
    frame=pd.read_csv(path)
    assert {'a','b','strict'}<=set(frame) and not frame[['a','b','strict']].isna().any().any()
    assert frame.strict.isin([True,False]).all()
    pairs=set()
    for r in frame[frame.strict].itertuples():
        a,b=sorted((int(r.a),int(r.b)))
        assert a!=b and a in DATA.index and b in DATA.index and (a,b) not in pairs
        pairs.add((a,b))
    return pairs


def neighbours(pairs):
    adj=defaultdict(set)
    for a,b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def gallery_sets(query):
    order=sorted(LABELS.unique(),key=lambda v:stable('panel/name/'+v))
    full=set(LABELS.index)-set(query)
    return {'available':full,'open_half0':full&set(LABELS[LABELS.isin(order[::2])].index),
                             'open_half1':full&set(LABELS[LABELS.isin(order[1::2])].index)}


def evidence(query,reference,adj):
    assert set(query).isdisjoint(reference) and reference<=set(LABELS.index)
    q=set(query)
    raw={}
    direct=set()
    inside={}
    actual_refs={}
    for i in query:
        ns=adj.get(i,set())
        refs=ns&reference
        inside[i]=ns&q
        actual_refs[i]=refs
        raw[i]={LABELS.at[j] for j in refs}
        direct.update((i,j) for j in inside[i] if i<j)
    by_method={}
    originals={i:next(iter(v)) for i,v in raw.items() if len(v)==1}
    for mode in METHODS:
        votes={}
        for i in query:
            other={originals[j] for j in inside[i] if j in originals} if mode=='one_hop' else set()
            votes[i]=raw[i]|other
        clean={i:next(iter(v)) for i,v in votes.items() if len(v)==1}
        conflicts={i for i,v in votes.items() if len(v)>1}
        by_method[mode]=(clean,conflicts,votes)
    return by_method,actual_refs,direct


def anchor_score(query,reference,clean,conflicts,votes,actual_refs,context):
    truth=DATA.identity.loc[query]
    has_true=truth.isin(set(LABELS.loc[list(reference)]))
    rows=[]
    for i,names in votes.items():
        if names:
            measured=pd.notna(truth.at[i])
            rows.append(dict(**context,photo=i,names='|'.join(sorted(names)),assigned=clean.get(i),
                             external_refs='|'.join(map(str,sorted(actual_refs[i]))),conflict=i in conflicts,
                             known=measured,truth=truth.at[i],true_reference_present=bool(has_true.at[i]) if measured else None,
                             correct_name=bool(clean.get(i)==truth.at[i]) if measured and i in clean else None))
    assigned=truth.index.isin(clean)
    known=truth.notna().to_numpy()
    names=pd.Series(clean,dtype=object).reindex(query)
    correct=truth.eq(names).to_numpy()&known&assigned
    missing=known&~has_true.to_numpy()
    usable=known&has_true.to_numpy()
    stats=dict(**context,query=len(query),references=len(reference),known=int(known.sum()),available=int(usable.sum()),
               open=int(missing.sum()),assigned_known=int((assigned&known).sum()),closed_assigned=int((assigned&usable).sum()),
               correct=int(correct.sum()),correct_identities=int(truth[correct].nunique()),wrong_open=int((assigned&missing).sum()),
               open_abstained=int((~assigned&missing).sum()),unlabelled_assigned=int((assigned&~known).sum()),
               all_named=len(clean),distinct_assigned=len(set(clean.values())),conflicts=len(conflicts))
    return stats,rows


def correct_groups(base,clean,conflicts,direct):
    raw=pd.factorize(base)[0]
    codes=pd.Series(raw,index=base.index)
    groups=defaultdict(set)
    nxt=int(raw.max())+1
    split=0
    partial=0
    events=[]
    for group,sub in codes.groupby(codes,sort=False):
        members=set(sub.index)
        names={clean[i] for i in members if i in clean}
        if len(names)>1:
            if all(i in clean for i in members):
                for name in sorted(names):
                    split_members={i for i in members if clean[i]==name}
                    groups[nxt]=split_members
                    codes.loc[list(split_members)]=nxt
                    nxt+=1
                split+=1
                decision='split'
            else:
                groups[group]=members
                partial+=1
                decision='insufficient_coverage'
            events.append(dict(action=decision,group=group,members='|'.join(map(str,sorted(members))),
                               names='|'.join(sorted(names)),anchored=sum(i in clean for i in members)))
        else:
            groups[group]=members
    by_name=defaultdict(list)
    for i,v in clean.items():
        by_name[v].append(i)
    anchors={tuple(sorted(pair)) for group in by_name.values() for pair in combinations(group,2)}
    links=anchors|direct
    priority=sorted(links,key=lambda pair:(-int(pair in anchors)-int(pair in direct),pair))
    merges=0
    for a,b in priority:
        left,right=codes.at[a],codes.at[b]
        if left==right:
            continue
        union=groups[left]|groups[right]
        if union&conflicts or len({clean[i] for i in union if i in clean})>1:
            continue
        if not all(tuple(sorted((i,j))) in links for i in groups[left] for j in groups[right]):
            continue
        codes.loc[list(groups[right])]=left
        groups[left]=union
        del groups[right]
        merges+=1
        events.append(dict(action='merge',group=left,members='|'.join(map(str,sorted(union))),
                           names='|'.join(sorted({clean[i] for i in union if i in clean})),anchored=sum(i in clean for i in union)))
    return codes,events,dict(split=split,partial_conflict=partial,merges=merges)


def compare(query,truth,baseline,pred,context):
    a,b=np.triu_indices(len(query),1)
    orig=baseline[a]==baseline[b]
    new=pred[a]==pred[b]
    changed=np.where(orig!=new)[0]
    rows=[]
    for z in changed:
        i,j=a[z],b[z]
        known=pd.notna(truth[i]) and pd.notna(truth[j])
        eq=truth[i]==truth[j] if known else False
        rows.append(dict(**context,a=int(min(query[i],query[j])),b=int(max(query[i],query[j])),
                         action='add' if new[z] else 'remove',known=known,
                         correct=bool(new[z]==eq) if known else None,
                         truth_a=truth[i],truth_b=truth[j],n_known_ends=int(pd.notna(truth[i]))+int(pd.notna(truth[j]))))
    record=dict(**context)
    for name in ('add','remove'):
        matches=[e for e in rows if e['action']==name]
        record[name]=len(matches)
        record[name+'_known']=sum(e['known'] for e in matches)
        record[name+'_correct']=sum(e['correct'] is True for e in matches)
    valid=pd.notna(truth)
    if valid.any():
        start=adjusted_rand_score(truth[valid],baseline[valid])
        end=adjusted_rand_score(truth[valid],pred[valid])
        record.update(ari_before=start,ari=end,delta=end-start)
    return record,rows


def direct_report(edge_rules):
    records=[]
    for name,edges in edge_rules.items():
        for a,b in sorted(edges):
            lab_a,lab_b=DATA.identity.loc[[a,b]]
            known=int(pd.notna(lab_a))+int(pd.notna(lab_b))
            records.append(dict(rule=name,a=a,b=b,labelled_ends=known,same_day=DATA.date[a]==DATA.date[b],
                                correct=bool(lab_a==lab_b) if known==2 else None,
                                animal=lab_a if known==2 and lab_a==lab_b else None))
    return pd.DataFrame(records,columns=['rule','a','b','labelled_ends','same_day','correct','animal'])


def compare_195(sets,adj):
    history=pd.read_csv(OUT/'195_salamander_physical_anchor_splits/predictions187.csv.gz',dtype={'stage':str})
    checked=[]
    for (name,stage),frame in history[history.rule.eq('complete')].groupby(['panel','stage']):
        parents=sets[name]
        old=frame.set_index('image_id').loc[parents.index]
        base=parents[stage]
        refs=gallery_sets(base.index)['available']
        data,_,_=evidence(base.index,refs,adj)
        clean,_,_=data['direct']
        # 195 complete implements only the split. Isolate that stage for an exact comparison.
        parts=base.astype(str).to_numpy(copy=True)
        for key,members in base.groupby(base,sort=False).groups.items():
            if all(i in clean for i in members):
                for i in members:
                    parts[base.index.get_loc(i)]=str(key)+'/'+clean[i]
        i,j=np.triu_indices(len(old),1)
        def diff(a,b):
            return int(((a[i]==a[j])!=(b[i]==b[j])).sum())
        before=diff(old.before.to_numpy(),base.to_numpy())
        after=diff(old.after.to_numpy(),parts)
        assert before==after==0,(name,stage,before,after)
        checked.append(dict(panel=name,base=stage,before_differences=before,after_split_differences=after))
    assert len(checked)==20
    return pd.DataFrame(checked)


def save_frame(frame,file):
    frame.to_csv(DEST/('transfer_'+file),index=False)


def run(prepare=False):
    episodes=make_episodes()
    save_frame(episodes,'episodes.csv.gz')
    if prepare:
        return
    old=strict_edges(OLD/'salamander_matches.csv')
    fresh=strict_edges(DEST/'selected.csv')
    edge_rules={'old194':old,'new196':fresh-old,'all196':fresh,'union':fresh|old}
    edge_audit=direct_report(edge_rules)
    save_frame(edge_audit,'input_edges.csv.gz')
    adjacency={k:neighbours(v) for k,v in edge_rules.items()}
    sets=dict(panels('salamander'))
    check_test('salamander',sets['test'])
    save_frame(compare_195(sets,adjacency['old194']),'reproduction_195.csv')
    all_stats,anchor_rows,records,pair_rows,groups,comparison_labels,repro=[],[],[],[],[],[],[]
    for name,frame in sets.items():
        galleries=gallery_sets(frame.index)
        if name=='test':
            galleries={'available':galleries['available']}
        for gallery,refs in galleries.items():
            previous={}
            labels={}
            for rule in RULES:
                evidence_sets,refmap,direct=evidence(frame.index,refs,adjacency[rule])
                for method,(clean,conflicts,votes) in evidence_sets.items():
                    ctx=dict(panel=name,gallery=gallery,rule=rule,method=method)
                    stats,details=anchor_score(frame.index,refs,clean,conflicts,votes,refmap,ctx)
                    all_stats.append(stats)
                    anchor_rows.extend(details)
                    if method=='one_hop' and gallery=='available' and rule in ('old194','union','new196'):
                        labels[rule]=clean
                    for base in frame:
                        pred,events,structure=correct_groups(frame[base],clean,conflicts,direct)
                        key=base+'_'+method
                        if rule=='old194':
                            previous[key]=pred.to_numpy()
                        truth=DATA.identity.loc[frame.index].to_numpy()
                        for against,origin in [('base',frame[base].to_numpy()),('old194',previous[key])]:
                            ctx2=ctx|dict(base=base,against=against)
                            res,ed=compare(frame.index.to_numpy(),truth,origin,pred.to_numpy(),ctx2)
                            records.append(res|structure)
                            pair_rows.extend(ed)
                        groups.extend([ctx|dict(base=base)|ev for ev in events])
                        if name=='test':
                            repr_key=base+'_'+method+'_'+rule
                            repro.append(pd.DataFrame({repr_key:pred},index=frame.index))
            if labels:
                for i in frame.index:
                    a,b=labels['old194'].get(i),labels['union'].get(i)
                    if a is not None or b is not None:
                        comparison_labels.append(dict(panel=name,photo=i,old194=a,union=b,new196=labels['new196'].get(i),
                           existing_same_photo_name=a==b,new_name_somewhere=b is not None and b not in set(labels['old194'].values()),
                           known=pd.notna(DATA.identity.at[i]),truth=DATA.identity.at[i]))
    for name,e in episodes.groupby('panel'):
        query=pd.Index(e.loc[e.part=='query','image_id'])
        refs=set(e.loc[e.part=='reference','image_id'])
        for rule in RULES:
            by_method,raw,_=evidence(query,refs,adjacency[rule])
            for method,(clean,conflicts,votes) in by_method.items():
                ctx=dict(panel=name,gallery='fresh',rule=rule,method=method)
                stats,details=anchor_score(query,refs,clean,conflicts,votes,raw,ctx)
                all_stats.append(stats)
                anchor_rows.extend(details)
    anchors=pd.DataFrame(all_stats)
    save_frame(anchors,'anchors.csv')
    save_frame(pd.DataFrame(anchor_rows,columns=['panel','gallery','rule','method','photo','names','assigned','external_refs',
               'conflict','known','truth','true_reference_present','correct_name']),'anchor_details.csv.gz')
    save_frame(pd.DataFrame(comparison_labels,columns=['panel','photo','old194','union','new196','existing_same_photo_name',
               'new_name_somewhere','known','truth']),'new_names.csv')
    save_frame(pd.DataFrame(groups,columns=['panel','gallery','rule','method','base','action','group','members','names','anchored']),'group_decisions.csv.gz')
    scores=pd.DataFrame(records)
    save_frame(scores,'evaluation.csv')
    edges=pd.DataFrame(pair_rows,columns=['panel','gallery','rule','method','base','against','a','b','action','known','correct','truth_a','truth_b','n_known_ends'])
    save_frame(edges,'edits.csv.gz')
    test=pd.concat([sets['test'],*repro],axis=1)
    test.to_csv(DEST/'transfer_test_predictions.csv')
    decision=[]
    for b in sets['test'].columns:
        z=scores[(scores.base==b)&scores.rule.eq('union')&scores.gallery.eq('available')&scores.method.eq('one_hop')&scores.against.eq('old194')]
        e=edges[edges.base.eq(b)&edges.rule.eq('union')&edges.gallery.eq('available')&edges.method.eq('one_hop')&edges.against.eq('old194')&edges.known.eq(True)&edges.panel.ne('test')].drop_duplicates(['a','b','action'])
        precision={}
        for act in ['add','remove']:
            v=e[e.action.eq(act)]
            precision[act]=dict(pairs=len(v),correct=int(v.correct.eq(True).sum()))
        who=set(e.loc[e.correct.eq(True),'truth_a'])|set(e.loc[e.correct.eq(True),'truth_b'])
        q=z[z.panel.eq('test')].iloc[0]
        changed=int(q['add']+q['remove'])
        directions={act for act in ['add','remove'] if q[act]>0 or precision[act]['pairs']>0}
        precise=all(precision[act]['pairs']>0 and precision[act]['correct']>=.95*precision[act]['pairs'] for act in directions)
        closed=z[z.panel.ne('test')]
        open_queries=anchors[anchors.panel.str.startswith('fresh_')&anchors.rule.eq('union')&anchors.method.eq('one_hop')]
        fit=bool(changed and len(who)>=3 and precise and closed.delta.ge(-1e-12).all() and open_queries.wrong_open.sum()==0)
        decision.append(dict(base=b,qualified=fit,test_differences_beyond_194=changed,known_animals=len(who),**precision))
    (DEST/'transfer_decision.json').write_text(json.dumps(decision,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    run(parser.parse_args().prepare)
