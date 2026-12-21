import pickle
from concurrent.futures import ProcessPoolExecutor

import cv2

from experiments.salamander_crossview_miew.train import rows_for_run
from experiments.salamander_gland.local import OUT, locate


def extract(task):
    cv2.setNumThreads(1)
    idx, view = task
    return idx, locate(idx, view)


if __name__ == "__main__":
    rows = rows_for_run().query("orientation in ['top','right']")
    with ProcessPoolExecutor(5) as pool:
        features = dict(
            pool.map(extract, zip(rows.image_id, rows.orientation), chunksize=4)
        )
    with (OUT / "features.pkl").open("wb") as f:
        pickle.dump(features, f)
    print(
        "localized", sum(g is not None for g in features.values()), "/", len(features)
    )
