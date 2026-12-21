"""Transfer direct pixel matches and independently retrieved labelled anchors to full groups."""
import argparse
from itertools import combinations
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.conditional_submission import verified
from experiments.graphs import META, NAMES, OUT
from experiments.visual_recaptures import DEST

LYNX=OUT/'185_lynx_verified_small_merges'
TURTLE=OUT/'172_turtle_stable_head_merges'
SAL=OUT/'187_salamander_ordered_spots'


def load(path):
    return pd.read_csv(path,dtype={'image_id':int}).set_index('image_id')


def panels(kind):
    if kind=='salamander':
        for path in sorted(SAL.glob('*_107_predictions.csv')):
            panel=path.name.removesuffix('_107_predictions.csv')
            second=load(SAL/f'{panel}_146_predictions.csv').before
            first=load(path).before
            assert first.index.equals(second.index)
            yield panel,pd.DataFrame({'107':first,'146':second})
    elif kind=='turtle':
        for path in sorted(TURTLE.glob('*_after_season_predictions.csv')):
            yield (path.name.removesuffix('_after_season_predictions.csv'),
                   load(path)[['before','fixed_one_day']].set_axis(['75','172'],axis=1))
    else:
        for name in ('mixed','full_capped','unseen','panel_a','panel_b','panel_a_mix0','panel_a_mix1',
                     'panel_b_mix0','panel_b_mix1','test'):
            yield name,load(LYNX/f'{name}_predictions.csv')[['original','main']].set_axis(['107','189'],axis=1)
        for name in ('new_a','new_b'):
            d=load(OUT/'189_lynx_merge_ari_transfer'/f'{name}_predictions.csv')
            yield name,d[['parent63','main']].set_axis(['107','189'],axis=1)


def check_test(kind,frame):
    _,winner=verified(OUT/'107_salamander_density_repeats/odevzdani')
    folder={'turtle':TURTLE/'po_sezonnim_slouceni','salamander':OUT/'146_salamander_majority/s_opakovanou_hustotou',
            'lynx':OUT/'189_lynx_merge_ari_transfer'}[kind]
    manifest=json.loads((folder/'manifest.json').read_text())
    later=folder/manifest['filename']
    assert hashlib.sha256(later.read_bytes()).hexdigest()==manifest['sha256']
    for column,file in zip(frame.columns,[winner,later],strict=True):
        labels=load(file).cluster.loc[frame.index].to_numpy()
        original=frame[column].to_numpy()
        np.testing.assert_array_equal(labels[:,None]==labels,original[:,None]==original)


def evidence(frame,edges):
    ids=set(frame.index)
    anchors={}
    direct={}
    for e in edges.itertuples():
        present=(e.a in ids,e.b in ids)
        w=min(e.fine,e.coarse)
        if all(present):
            direct[tuple(sorted([e.a,e.b]))]=w
        elif any(present):
            query,ref=(e.a,e.b) if present[0] else (e.b,e.a)
            identity=META.at[ref,'identity']
            if pd.notna(identity):
                by_name=anchors.setdefault(query,{})
                by_name[identity]=max(by_name.get(identity,0),w)
    clean={key:next(iter(d)) for key,d in anchors.items() if len(d)==1}
    conflict=set(anchors)-set(clean)
    links=direct.copy()
    by_label={}
    for key,label in clean.items():
        by_label.setdefault(label,[]).append(key)
    for name,members in by_label.items():
        for a,b in combinations(sorted(members),2):
            pair=(a,b)
            links[pair]=max(links.get(pair,0),min(anchors[a][name],anchors[b][name]))
    return anchors, clean, conflict, direct,links


def apply(base,clean,conflict,links):
    # Unlabelled photos can join through a direct match. When multiple groups
    # are joined, recheck every cross-pair against the resulting full group.
    groups={g:set(v) for g,v in base.groupby(base,sort=False).groups.items()}
    membership=base.to_dict()
    edits=[]
    for (a,b),strength in sorted(links.items(),key=lambda item:(-item[1],item[0])):
        one,two=membership[a],membership[b]
        if one==two:
            continue
        together=groups[one]|groups[two]
        if conflict & together or len({clean[v] for v in together if v in clean})>1:
            continue
        cross=[tuple(sorted((i,j))) for i in groups[one] for j in groups[two]]
        if not all(pair in links for pair in cross):
            continue
        edits.extend(cross)
        for v in groups[two]:
            membership[v]=one
        groups[one]=together
        del groups[two]
    return pd.Series(membership).loc[base.index],edits


def direct_stats(edges):
    records=[]
    for method in ('strict','loose'):
        selected=edges[edges[method]]
        left=META.loc[selected.a].reset_index()
        right=META.loc[selected.b].reset_index()
        known=left.identity.notna()&right.identity.notna()
        same=left.identity.eq(right.identity)
        dated=left.date.notna()&right.date.notna()
        for label,mask in [('labelled',known),('different_dates',known&dated&left.date.ne(right.date)),
                           ('same_date',known&dated&left.date.eq(right.date)),
                           ('competition_both',left.identity.isna()&right.identity.isna()),
                           ('gallery_to_competition',left.identity.isna()^right.identity.isna())]:
            records.append(dict(method=method,set=label,pairs=int(mask.sum()),
                correct=int((mask&same).sum()) if mask.any() and known[mask].all() else None,
                correct_animals=left.identity[mask&same].nunique() if mask.any() and known[mask].all() else None))
    return records


def run(kind):
    edges=pd.read_csv(DEST/f'{kind}_pairs.csv.gz')
    filtered=edges[edges.loose].copy()
    # All endpoint labels used for scoring come from the original split manifest.
    assert set(META.dataset.loc[np.r_[edges.a.unique(),edges.b.unique()]])=={NAMES[kind]}
    pd.DataFrame(direct_stats(edges)).to_csv(DEST/f'{kind}_direct.csv',index=False)
    filtered.to_csv(DEST/f'{kind}_matches.csv',index=False)
    results=[]
    changes=[]
    anchor_rows=[]
    for panel,frame in panels(kind):
        if panel=='test':
            check_test(kind,frame)
        assert frame.index.is_unique and not frame.isna().any().any()
        truth=META.identity.loc[frame.index]
        known=truth.notna()
        output=frame.copy()
        for rule in ('strict','loose'):
            raw,clean,ambiguous,direct,links=evidence(frame,filtered[filtered[rule]])
            for photo,names in raw.items():
                for name,score in names.items():
                    anchor_rows.append(dict(panel=panel,rule=rule,photo=photo,name=name,score=score,unique=photo in clean,
                                            matches_labels=(truth[photo]==name) if known[photo] else None))
            for col in frame:
                base=frame[col]
                pred,added=apply(base,clean,ambiguous,links)
                output[col+'_'+rule]=pred
                labelled=[]
                for a,b in added:
                    same=bool(truth[a]==truth[b]) if known[a] and known[b] else None
                    if same is not None:
                        labelled.append(same)
                    changes.append(dict(panel=panel,base=col,rule=rule,a=a,b=b,correct=same,
                                        direct=(a,b) in direct,same_anchors=a in clean and clean[a]==clean.get(b)))
                conflict_groups=sum(len({clean[i] for i in members if i in clean})>1
                                    for members in base.groupby(base,sort=False).groups.values())
                info=dict(panel=panel,base=col,rule=rule,photos=len(base),known=int(known.sum()),
                          same_frame=len(direct),anchors=len(clean),ambiguous_images=len(ambiguous),
                          groups_with_conflicting_anchors=conflict_groups,added=len(added),known_edits=len(labelled),
                          correct=sum(labelled),merged=int(base.nunique()-pred.nunique()))
                if known.any():
                    before=adjusted_rand_score(truth[known],base[known])
                    info['delta']=adjusted_rand_score(truth[known],pred[known])-before
                results.append(info)
        if panel=='test':
            output.to_csv(DEST/f'{kind}_test_predictions.csv')
    pd.DataFrame(results).to_csv(DEST/f'{kind}_evaluation.csv',index=False)
    pd.DataFrame(changes,columns=['panel','base','rule','a','b','correct','direct','same_anchors']).to_csv(
        DEST/f'{kind}_edits.csv',index=False)
    pd.DataFrame(anchor_rows).to_csv(DEST/f'{kind}_anchors.csv.gz',index=False)
    print(pd.DataFrame(results).query("rule=='strict'")[['panel','base','added','known_edits','correct','delta']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=list(NAMES))
    run(parser.parse_args().kind)
