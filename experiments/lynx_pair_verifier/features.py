"""Cache all-view tuning embeddings for identities outside the evaluation set."""

from pathlib import Path

import torch

from experiments.hsu_reproduction.data import LYNX, OUTPUT, splits
from experiments.hsu_reproduction.features import MIEW_SIZE, embed, load_global

OUT = Path(__file__).resolve().parent
NAMES = ("miew_ft", "miew", "dino")


def tuning_rows(meta, holdout):
    return meta[
        meta.dataset.eq(LYNX)
        & meta.role.eq("tuning")
        & ~meta.identity.isin(holdout.identity)
    ].reset_index(drop=True)


def main():
    torch.set_num_threads(2)
    meta, _, views = splits()
    rows = tuning_rows(meta, views[LYNX]["holdout"])
    for name in NAMES:
        model = load_global("miew" if name == "miew_ft" else name)
        if name == "miew_ft":
            model.load_state_dict(
                torch.load(OUTPUT / "weights" / f"{LYNX}.pt", weights_only=True),
                strict=False,
            )
        embed(
            name,
            model.cuda().eval(),
            rows,
            LYNX,
            "tuning",
            518 if name == "dino" else MIEW_SIZE,
            destination=OUT,
        )
        del model


if __name__ == "__main__":
    main()
