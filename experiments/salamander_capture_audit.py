"""Audit same-day image evidence against the labelled capture pairs and the earlier verifier."""
import numpy as np
import pandas as pd

from experiments.graphs import META
from experiments.salamander_capture_alignment import DEST,canonical
from experiments.visual_recaptures import DEST as OLD,inputs


def illustration(examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not examples:
        return
    ids,images,masks=inputs('salamander')
    pos=pd.Index(ids)
    fig,axes=plt.subplots(len(examples),2,figsize=(5.8,3.8*len(examples)),squeeze=False)
    for row,(caption,entry) in enumerate(examples):
        for col,key in enumerate((entry.a,entry.b)):
            i=pos.get_loc(key)
            image,mask=canonical(images[i],masks[i])
            if col and entry.flipped:
                image,mask=image[::-1,::-1],mask[::-1,::-1]
            axes[row,col].imshow(np.where(mask,image,0),cmap='gray',vmin=0,vmax=255)
            name=META.at[key,'identity'].split('_')[-1]
            axes[row,col].set_title(f'Snímek {key} · jedinec {name}')
            axes[row,col].set_xticks([])
            axes[row,col].set_yticks([])
        axes[row,0].set_ylabel(caption)
    fig.tight_layout()
    fig.savefig(DEST/'oznacene_priklady.jpg',dpi=145,bbox_inches='tight')
    plt.close(fig)


def main():
    d=pd.read_csv(DEST/'selected.csv')
    previous=pd.read_csv(OLD/'salamander_matches.csv').query('strict')
    previous_pairs=set(zip(previous.a,previous.b))
    d['already194']=[(a,b) in previous_pairs for a,b in zip(d.a,d.b)]
    for k in ('a','b'):
        photos=META.loc[d[k]]
        for col in ('identity','date','orientation'):
            d[col+'_'+k]=photos[col].to_numpy()
    assert d.date_a.notna().all() and d.date_a.equals(d.date_b)
    d['known']=d.identity_a.notna()&d.identity_b.notna()
    d['same']=d.known & d.identity_a.eq(d.identity_b)
    d['type']=np.select([d.known,d.identity_a.isna()&d.identity_b.isna()],['labelled','both_test'],default='gallery_test')
    same_view=d.orientation_a.eq(d.orientation_b)
    summaries=[]
    counts=[]
    for method in ('already194','strict','three'):
        for part,subset in [('any',d),('new_only',d[~d.already194])]:
            for kind,group in subset.groupby('type'):
                for view,frame in [('all',group),('same_view',group[same_view.loc[group.index]]),
                                   ('different_views',group[~same_view.loc[group.index]])]:
                    positives=frame[frame[method]]
                    correct=positives[positives.same]
                    summaries.append(dict(method=method,part=part,source=kind,view=view,opportunities=len(frame),
                         selected=len(positives),true_pairs=int(frame.same.sum()) if kind=='labelled' else None,
                         correct=len(correct) if kind=='labelled' else None,
                         correct_identities=correct.identity_a.nunique() if kind=='labelled' else None,
                         capture_dates=positives.date_a.nunique()))
        known=d[d.known&d[method]]
        for day,g in known.groupby('date_a'):
            counts.append(dict(method=method,day=day,selected=len(g),correct=int(g.same.sum()),
                               others=len(known)-len(g),correct_on_others=int(known.same.sum()-g.same.sum())))
    pd.DataFrame(summaries).to_csv(DEST/'direct_summary.csv',index=False)
    pd.DataFrame(counts).to_csv(DEST/'dates.csv',index=False)
    direct=d[d.strict|d.already194]
    direct.to_csv(DEST/'direct_matches.csv',index=False)
    examples=[]
    for name,q in [('Chybná shoda',direct[direct.known&direct.strict&~direct.same]),
                   ('Nová správná shoda',direct[direct.same&direct.strict&~direct.already194]),
                   ('Shoda potvrzená i ve 194',direct[direct.same&direct.strict&direct.already194])]:
        if not q.empty:
            row=q.sort_values(['cells','strength'],ascending=False).iloc[0]
            examples.append((name,row))
    illustration(examples)
    print(pd.DataFrame(summaries).query("method=='strict' and view=='all'").to_string(index=False),flush=True)


if __name__=='__main__':
    main()
