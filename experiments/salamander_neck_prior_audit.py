"""Audit the new neck pixels on frozen earlier gland proposals, after the primary evaluation."""
import numpy as np
import pandas as pd

from experiments.graphs import META,OUT
from experiments.salamander_neck_registration import DEST


def main():
    with np.load(DEST/'registration.npz') as data:
        top=pd.Index(data['top']); side=pd.Index(data['right_ids'])
        right=data['right'].astype('f'); wrong=data['wrong'].astype('f')
    visible=(right[:,:,5]>0)&(wrong[:,:,5]>0)
    pr=(right[:,:,1]+right[:,:,3])/2
    op=(wrong[:,:,1]+wrong[:,:,3])/2
    fixed=visible&(pr>op)&(right[:,:,2]>0)&(right[:,:,4]>0)
    votes=pd.read_csv(OUT/'102_salamander_gland_texture/votes.csv.gz').query("method=='joint'")
    decisions=pd.read_csv(OUT/'103_salamander_multiple_gland_views/selected_groups.csv')
    decisions=decisions[decisions.role=='test']
    special=[pd.DataFrame({'top':decisions['top'+str(k)],'right':decisions['side'+str(k)],'pool':decisions.pool,'role':'test'}) for k in (1,2)]
    def read_rows(frame,source):
        d=frame[['top','right','pool','role']].drop_duplicates().copy()
        i=top.get_indexer(d.top);j=side.get_indexer(d.right)
        assert i.min()>=0 and j.min()>=0
        d['source']=source;d['measurable']=visible[i,j]; d['score_right']=pr[i,j];d['score_opposite']=op[i,j]
        d['supported']=fixed[i,j]
        d['correct']=[(META.identity.loc[k]==META.identity.loc[l]) if pd.notna(META.identity.loc[k]) else None for k,l in zip(d.top,d.right,strict=True)]
        return d
    all_pairs=pd.concat([read_rows(votes,'102'),read_rows(pd.concat(special),'103')],ignore_index=True)
    for stage in (107,146):
        parent=pd.read_csv(DEST/f'test_{stage}_predictions.csv').set_index('image_id').before
        mask=all_pairs.role.eq('test')
        all_pairs.loc[mask,'across'+str(stage)]=all_pairs.top[mask].map(parent).ne(all_pairs.right[mask].map(parent))
    all_pairs.to_csv(DEST/'earlier_candidates.csv',index=False)
    grouped=[]
    for (source,role),subset in all_pairs.groupby(['source','role']):
        d=subset.drop_duplicates(['top','right'])
        valid=d[d.supported]
        grouped.append(dict(source=source,role=role,pairs=len(d),measurable=int(d.measurable.sum()),supported=len(valid),
            known=int(d.correct.notna().sum()),correct=d.correct.eq(True).sum(),correct_supported=valid.correct.eq(True).sum(),
            supported_across107=valid.across107.eq(True).sum() if role=='test' else None,
            supported_across146=valid.across146.eq(True).sum() if role=='test' else None))
    pd.DataFrame(grouped).to_csv(DEST/'earlier_summary.csv',index=False)
    # Document which physical pixels entered the registration, with the original photographs and both anatomical halves.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    from experiments.salamander_gland import local as gland
    with np.load(DEST/'strips.npz') as data:
        ids=pd.Index(data['ids']); primary=data['primary']; decoy=data['opposite']
    example=all_pairs[(all_pairs.source=='102')&(all_pairs.role=='common')&all_pairs.correct.eq(True)].sort_values(['supported','measurable','score_right'],ascending=False).iloc[0]
    target=all_pairs[all_pairs.source=='103'].iloc[0]
    fig,axes=plt.subplots(2,5,figsize=(11,4.1),layout='constrained')
    for row,pair in enumerate([example,target]):
        indices=(int(pair.top),int(pair.right))
        t,p=ids.get_indexer(indices)
        for column,image_id in enumerate(indices):
            image=cv2.imread(str(gland.SEG/gland.RECORDS[image_id]['rgb_path']))
            axes[row,column].imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); axes[row,column].set_title(f'{("Hřbet","Pravý bok")[column]} {image_id}',fontsize=9)
        for j,(im,title) in enumerate([(primary[t],'Pravá strana hřbetu'),(decoy[t],'Levá kontrola'),(primary[p],'Pravý bok')],2):
            val=np.ma.array(im[:,:,0],mask=(im[:,:,2]==0))
            cmap=plt.get_cmap('RdYlBu_r').copy();cmap.set_bad('#dbdbdb')
            axes[row,j].imshow(val,cmap=cmap,vmin=45,vmax=209);axes[row,j].set_title(title,fontsize=9)
        for ax in axes[row]:
            ax.set(xticks=[],yticks=[])
        axes[row,0].set_ylabel(('Stejný mlok','Kandidát 103')[row],fontsize=9)
    fig.savefig(DEST/'priklady.png',dpi=145);plt.close(fig)


if __name__=='__main__':
    main()
