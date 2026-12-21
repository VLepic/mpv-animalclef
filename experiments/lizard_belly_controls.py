"""Check the layout and retrieval under known transforms on training photos."""
import cv2
import numpy as np
import pandas as pd
import torch

from experiments import lizard_dense_belly as belly


def controls():
    rows = belly.sources('fit')
    chosen = rows.groupby('identity').head(1).sample(32,random_state=126).index
    near,dist = belly.constraints()
    with np.load(belly.DEST/'fit_belly.npz') as data:
        ids = pd.Index(data['ids'])
        bank = torch.as_tensor(data['vectors'],device='cuda')
    records = []
    rng = np.random.default_rng(126)
    for key in chosen:
        index = ids.get_loc(key)
        image,mask = belly.raw_image(key,'fit')
        for case in ('unmodified','rotated_light','bent_light'):
            if case=='unmodified':
                rgb,alpha = image,mask
            else:
                mx = cv2.getRotationMatrix2D((255.5,255.5),float(rng.uniform(25,65)),float(rng.uniform(.78,.93)))
                mx[:,2] += 64
                rgb = cv2.warpAffine(image,mx,(640,640))
                alpha = cv2.warpAffine(mask.astype('uint8'),mx,(640,640),flags=cv2.INTER_NEAREST)
                if case=='bent_light':
                    y,x = np.indices((640,640),dtype='f')
                    x += 8*np.sin(y/55.)
                    y += 5*np.sin(x/49.)
                    rgb = cv2.remap(rgb,x,y,cv2.INTER_LINEAR)
                    alpha = cv2.remap(alpha,x,y,cv2.INTER_NEAREST)
                rgb = np.rint(220*(rgb.astype('f')/255)**.75).astype('uint8')
            gray,_ = belly.canonical(rgb,alpha)
            vectors = [belly.descriptors(gray),belly.descriptors(np.ascontiguousarray(gray[::-1,::-1]))]
            v = torch.as_tensor(np.array(vectors),device='cuda',dtype=bank.dtype)
            scores = []
            for flip in range(2):
                direct = torch.matmul(v[0],bank[:,flip].transpose(1,2))
                rotated = torch.matmul(v[1],bank[:,1-flip].transpose(1,2)).flip((1,2))
                scores.append(belly.correspond((direct+rotated)*.5,near,dist)[0].float().cpu().numpy())
            score = np.maximum(*scores)
            own = score[index]
            # Count top ties explicitly, including the target.
            records.append(dict(image_id=key,case=case,rank=1+int((score>own).sum()),
                                tied=int((score==own).sum()),own=own,best_other=np.delete(score,index).max()))
    pd.DataFrame(records).to_csv(belly.DEST/'synthetic.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    controls()
