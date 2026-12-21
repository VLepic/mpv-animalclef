"""MiewID top/right retrieval on identities disjoint from the fixed holdout."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.hsu_reproduction.data import DATA, ROOT
from experiments.hsu_reproduction.features import Miew, Photos, normalize

OUT = Path(__file__).resolve().parent
PREV = ROOT / "experiments/salamander_unordered"
SEED = 50


def rows_for_run():
    split = pd.read_csv(PREV / "split.csv").query("role != 'test'")
    rows = split.merge(
        pd.read_csv(DATA / "metadata.csv"), on="image_id", validate="one_to_one"
    )
    rows = rows.sort_values("source_sha256").reset_index(drop=True)
    assert rows.groupby("identity").role.nunique().max() == 1
    assert rows.groupby("role").size().to_dict() == {
        "fit": 338,
        "cal": 332,
        "eval": 384,
    }
    return rows


class ResidualProjection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.down = nn.Linear(dim, 128, bias=False)
        self.up = nn.Linear(128, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return value + self.up(F.gelu(self.down(value)))


def final_layers(model):
    b = model.backbone
    return nn.Sequential(b.blocks[-1], b.conv_head, b.bn2, b.global_pool, model.bn)


@torch.no_grad()
def cache_inputs(model, rows):
    loader = DataLoader(
        Photos(rows, 512), batch_size=12, num_workers=4, pin_memory=True
    )
    b = model.backbone
    prefix = nn.Sequential(b.conv_stem, b.bn1, *list(b.blocks)[:-1])
    tail = final_layers(model)
    maps, vectors = [], []
    for images, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images = normalize(images)
            feature_map = prefix(images)
            vector = tail(feature_map)
            if not maps:
                torch.testing.assert_close(vector, model(images))
        maps.append(feature_map)
        vectors.append(vector.float())
    return torch.cat(maps), torch.cat(vectors)


def fit_batches(rows, frozen):
    train = rows.role.eq("fit").to_numpy()
    labels = rows.identity.to_numpy()
    top = rows.index[train & rows.orientation.eq("top")].to_numpy()
    right = rows.index[train & rows.orientation.eq("right")].to_numpy()
    identities = np.intersect1d(labels[top], labels[right])
    sim = (frozen @ frozen.T).cpu().numpy()
    hard = {}
    for origin, target in ((top, right), (right, top)):
        for i in origin:
            other = target[labels[target] != labels[i]]
            hard[i] = other[np.argsort(-sim[i, other], kind="stable")[:12]]
    choices = {
        y: (top[labels[top] == y], right[labels[right] == y]) for y in identities
    }
    rng = np.random.default_rng(SEED)
    for _ in range(6):
        batches = []
        for _ in range(12):
            a, b = np.array(
                [
                    (rng.choice(choices[y][0]), rng.choice(choices[y][1]))
                    for y in rng.choice(identities, 8, replace=False)
                ]
            ).T
            negative_right = [rng.choice(hard[i]) for i in a]
            negative_top = [rng.choice(hard[i]) for i in b]
            batches.append(
                (
                    np.unique(np.r_[a, negative_top]),
                    np.unique(np.r_[b, negative_right]),
                    a,
                    b,
                )
            )
        yield batches


def contrast(logits, positive):
    logp = logits.log_softmax(dim=1)
    return -(logp * positive).sum(dim=1).div(positive.sum(dim=1)).mean()


def cross_ap(vectors, rows, role):
    selected = rows.role == role
    top = rows.index[selected & rows.orientation.eq("top")].to_numpy()
    right = rows.index[selected & rows.orientation.eq("right")].to_numpy()
    labels = rows.identity.to_numpy()
    return average_precision_score(
        (labels[top, None] == labels[right]).ravel(),
        (vectors[top] @ vectors[right].T).ravel(),
    )


@torch.no_grad()
def encode(net, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return (
            torch.cat([F.normalize(net(batch).float()) for batch in x.split(16)])
            .cpu()
            .numpy()
        )


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows = rows_for_run()
    model = Miew().cuda().eval().requires_grad_(False)
    maps, raw = cache_inputs(model, rows)
    frozen = F.normalize(raw)
    vectors = {"frozen": frozen.cpu().numpy()}
    history = []
    y = rows.identity.factorize()[0]
    for name in ("projection", "lastblock"):
        if name == "projection":
            net = ResidualProjection(raw.shape[1]).cuda()
            x, lr = raw, 0.0003
        else:
            net = final_layers(model).eval()
            net[0].requires_grad_(True)
            x, lr = maps, 0.00005
        trainable = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        best = -1.0
        for epoch, batches in enumerate(fit_batches(rows, frozen), 1):
            losses = []
            for top, right, a, b in batches:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats = F.normalize(net(x[np.r_[top, right]]).float())
                t, r = feats.split([len(top), len(right)])
                logits = t @ r.T / 0.07
                positives = torch.from_numpy(y[top, None] == y[right]).cuda()
                ia, ib = np.searchsorted(top, a), np.searchsorted(right, b)
                loss = (
                    contrast(logits[ia], positives[ia])
                    + contrast(logits.T[ib], positives.T[ib])
                ) / 2
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            encoded = encode(net, x)
            ap = cross_ap(encoded, rows, "cal")
            history.append(
                {
                    "model": name,
                    "epoch": epoch,
                    "loss": np.mean(losses),
                    "cal_ap": ap,
                    "parameters": sum(p.numel() for p in trainable),
                }
            )
            if ap > best:
                best = ap
                vectors[name] = encoded
                torch.save(
                    {
                        n: p.detach().cpu()
                        for n, p in net.named_parameters()
                        if p.requires_grad
                    },
                    OUT / f"{name}.pt",
                )
            print(name, epoch, ap, flush=True)
    pd.DataFrame(history).to_csv(OUT / "training.csv", index=False)
    np.savez_compressed(
        OUT / "vectors.npz", image_id=rows.image_id.to_numpy(), **vectors
    )


if __name__ == "__main__":
    main()
