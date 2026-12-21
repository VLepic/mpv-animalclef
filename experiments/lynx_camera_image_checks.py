"""Verify what background the supplied files actually expose and test scene masking."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from experiments.hsu_reproduction.data import DATA
from experiments.graphs import META, ROOT
from experiments.lynx_camera_background import DEST, block_image
from experiments.lynx_flank_tokens import DEST as FUR


def metadata():
    frame=META[META.dataset=='LynxID2025']
    def exif(key):
        with Image.open(DATA/frame.at[key,'path']) as im:
            info=im.getexif()
            extended=info.get_ifd(0x8769) if 0x8769 in info else {}
            tags=set(info)|set(extended)
            return len(tags)>0,any(k in tags for k in (0x010f,0x0110)),any(k in tags for k in (0xa431,0xc62f)),0x8825 in tags
    with ThreadPoolExecutor(max_workers=8) as pool:
        flags=np.asarray(list(pool.map(exif,frame.index)),dtype=bool)
    stats=pd.DataFrame(flags,columns=['any_exif','make_or_model','camera_serial','gps'],index=frame.index)
    app=pd.read_csv(DEST/'image_appearance.csv').set_index('image_id')
    covers=pd.read_csv(DEST/'coverage.csv').set_index('image_id')
    merged=frame[['split']].join(stats).join(app).join(covers)
    summary=[]
    for which,group in merged.groupby('split'):
        x=group.dark_fraction.dropna()
        summary.append(dict(split=which,photos=len(group),good_masks=group['mask'].sum(),complete_black=(x==1).sum(),
                            over_99_percent_black=(x>=.99).sum(),median_black=x.median(),mean_black=x.mean(),
                            has_eight_cells=(group.usable_cells>=8).sum(),**group[stats.columns].sum().to_dict()))
    pd.DataFrame(summary).to_csv(DEST/'image_summary.csv',index=False)


def similarity(a,ma,b,mb):
    good=ma & mb
    return (a[good]*b[good]).sum(axis=1).mean() if good.sum()>=8 else np.nan


def controls():
    rng=np.random.default_rng(183)
    masks=ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json'
    folder=Path(json.loads(masks.read_text())['root'])
    records={int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    image_coverage=pd.read_csv(DEST/'coverage.csv').set_index('image_id')
    ids=list(image_coverage.nlargest(24,'usable_cells').index)
    candidates=image_coverage.index[image_coverage['mask'] & ~image_coverage.index.isin(ids)]
    ids.extend(rng.choice(candidates,16,replace=False))
    report=[]
    for key in ids:
        im=cv2.imread(str(DATA/META.at[key,'path']),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        mask=cv2.imread(str(folder/records[key]['mask_path']),0)>0
        competitor=im.copy()
        competitor[mask]=rng.integers(0,256,(mask.sum(),3),dtype=np.uint8)
        d,m,c=block_image(im,mask)
        e,n,f=block_image(competitor,mask)
        assert np.array_equal(d,e) and np.array_equal(m,n) and np.array_equal(c,f)
        report.append(dict(test='changed_foreground',image_id=key,usable=int(m.sum()),max_difference=float(np.abs(d-e).max())))
    for i in range(24):
        source=rng.integers(0,256,(128,160,3),dtype=np.uint8)
        x,y=np.meshgrid(np.arange(160),np.arange(128))
        mask=((x-80)/23)**2+((y-60)/26)**2<1
        d,m,_=block_image(source,mask)
        exposed=(.8*source+20).astype(np.uint8)
        e,n,_=block_image(exposed,mask)
        move,nm,_=block_image(np.roll(exposed,16,axis=1),np.roll(mask,16,axis=1))
        s=similarity(d,m,e,n); bad=similarity(d,m,move,nm)
        assert s>.99 and bad<.30
        report.append(dict(test='synthetic_background',image_id=i,usable=int(m.sum()),aligned=float(s),shifted=float(bad)))
    fur=np.load(DEST/'fur.npy',mmap_mode='r')
    all_ids=image_coverage.index
    for side in ('left','right'):
        pos=pd.read_csv(FUR/f'{side}_tokens.csv').set_index('image_id')
        good=pos.index[(pos.end-pos.start)>=12]
        ref=np.load(FUR/f'{side}_matches.npy',mmap_mode='r')
        for _ in range(12):
            i,j=rng.choice(good,2,replace=False)
            def direct(query,target):
                row=pos.loc[query]
                v=ref[int(row.start):int(row.end),pos.index.get_loc(target)].astype('f')/127.5-1
                return float(np.sort(v)[-12:].mean())
            distance=abs(float(fur[all_ids.get_loc(i),all_ids.get_loc(j)])-min(direct(i,j),direct(j,i)))
            assert distance<.0005
            report.append(dict(test='fur_'+side,image_id=i,other=j,max_difference=distance))
    pd.DataFrame(report).to_csv(DEST/'input_controls.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(1)
    metadata()
    controls()
