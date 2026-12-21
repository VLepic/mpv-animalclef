"""Cross-check older accepted names and show the physical references for the disputed triplet."""
import json
import numpy as np
import pandas as pd

from experiments.graphs import META,OUT
from experiments.visual_recaptures import inputs
from experiments.salamander_anchor_opportunities import DEST


def main():
    current=pd.read_csv(DEST/'test_names.csv').query("stage==146").set_index('photo')
    previous=pd.read_csv(OUT/'159_salamander_pore_gallery/votes.csv.gz').rename(columns={'Unnamed: 0':'photo'})
    previous=previous[previous.panel.eq('test')&previous.photo.isin([5335,5366,5464,5445,5568,5569])]
    old=pd.read_csv(OUT/'153_salamander_anchored_cut/votes.csv.gz').rename(columns={'image_id':'photo'})
    old=old[old.panel.eq('test')&old.pool.eq('batch')&old.photo.isin(previous.photo)].copy()
    old['method']='153'
    votes=pd.concat([old,previous],ignore_index=True)[['method','photo','anchor','pass']]
    votes['physical194']=votes.photo.map(current.physical_name)
    votes.to_csv(DEST/'earlier_names.csv',index=False)
    calc=pd.read_csv(DEST/'evaluation.csv',dtype={'stage':str})
    decision={}
    for step in (107,146):
        stage=str(step)
        data=calc.query("family=='187' and stage==@stage and cohort=='labelled' and rule=='verified_third'")
        measured=data[data.panel.isin(['holdout','new0','new1'])]
        assert len(measured)==3
        target=int(data.loc[data.panel=='test','removed'].item())
        decision[str(step)]={'test_removed':target,'full_labelled_removed':int(measured.known_removed.sum()),
                   'measured_positive_on_exact_base':bool((measured.delta>0).any()),
                   'observed_test_change_and_exact_panel_gain':bool(target>0 and (measured.delta>0).any())}
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids,gray,mask=inputs('salamander')
    index=pd.Index(ids)
    fig,axes=plt.subplots(1,5,figsize=(10,2.4),layout='constrained')
    for ax,key,title in zip(axes,[4012,5335,5366,5464,4297],
            ['Reference 31','Kotva 31','Bez přiřazení','Kotva 117','Reference 117'],strict=True):
        i=index.get_loc(key)
        ax.imshow(np.ma.array(gray[i],mask=mask[i]==0),cmap='gray',vmin=0,vmax=255)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel(f'{key} · {META.at[key,"date"]}',fontsize=9)
        ax.set(xticks=[],yticks=[])
    fig.savefig(DEST/'trojice.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
