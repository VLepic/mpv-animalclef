"""Check the signed contrast measurement on known photometric and geometric transforms."""
import cv2
import numpy as np
import pandas as pd

from experiments.lizard_registered_texture import DEST,directions,library,photos
from experiments.lizard_dense_belly import sources


def main():
    rows = sources('fit')
    ids = rows.groupby('identity').head(1).sample(32,random_state=132).index
    samples = photos('fit',ids)
    rng = np.random.default_rng(132)
    fn = library()
    records = []
    for key,(im,mask) in zip(ids,samples,strict=True):
        ys,xs = np.where(mask)
        sites = rng.choice(len(xs),6,replace=False)
        start = np.stack([xs[sites],ys[sites]],axis=1).astype('f')
        correct = cv2.getRotationMatrix2D((127.5,127.5),float(rng.uniform(-25,25)),.85).astype('f')
        target = cv2.warpAffine(np.rint(232*(im.astype('f')/255)**.75).astype('uint8'),correct,(256,256))
        safe = cv2.warpAffine(mask,correct,(256,256),flags=cv2.INTER_NEAREST)
        end = start@correct[:,:2].T+correct[:,2]
        for name,offset in [('correct',0.),('offset',12.)]:
            matrix = correct.copy()
            matrix[0,2] += offset
            matrix[:,2] = 2*(matrix[:,2]+.25-matrix[:,:2]@np.full(2,.25,'f'))
            score = directions(fn,(im,mask),(target,safe),matrix,(start+.25)*2,(end+.25)*2)
            records.append(dict(image_id=key,case=name,sites=score[0],contrasts=score[1],agreement=score[2],advantage=score[3]))
    df = pd.DataFrame(records)
    df.to_csv(DEST/'synthetic.csv',index=False)
    pivot = df.pivot(index='image_id',columns='case',values='agreement')
    assert (pivot.correct>pivot.offset).all()


if __name__=='__main__':
    cv2.setNumThreads(1)
    main()
