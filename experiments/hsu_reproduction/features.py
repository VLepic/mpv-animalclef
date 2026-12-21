"""Train and extract the global descriptors used by the local reproduction."""

from __future__ import annotations

import argparse
import json

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiments.hsu_reproduction.data import (
    LIZARD,
    LYNX,
    OUTPUT,
    ROOT,
    SALAMANDER,
    SEED,
    SPECIES,
    TURTLE,
    atomic_npz,
    load_image,
    splits,
    square,
)
from baseline.features import write_json

MIEW_SIZE = 512
TRAIN_SIZE = 384
TRAIN_EPOCHS = 4
SNAPSHOTS = ROOT / "models/hsu_hf"
MIEW = (
    SNAPSHOTS
    / "models--conservationxlabs--miewid-msv3/snapshots/4f1d7f2b521149e5fe34bb85f377248ce9971a7d/model.safetensors"
)
DINO = (
    SNAPSHOTS
    / "models--BVRA--MegaDescriptor-DINOv2-518/snapshots/49d73b447ce335ff39f7d491e68485c4d0c52592/pytorch_model.bin"
)


# Mirrors the public MiewID inference architecture described by HSU Lab.
class GeM(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([3.0]))

    def forward(self, value):
        value = value.float().clamp_min(1e-6)
        return value.pow(self.p).mean((-1, -2)).pow(self.p.reciprocal())


class Miew(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnetv2_rw_m", pretrained=False, num_classes=0
        )
        self.backbone.global_pool = GeM()
        self.bn = nn.BatchNorm1d(2152)
        weights = {
            key: value
            for key, value in load_file(str(MIEW)).items()
            if not key.startswith("final.")
        }
        self.load_state_dict(weights, strict=True)

    def forward(self, x):
        return self.bn(self.backbone(x))


class Photos(Dataset):
    def __init__(self, rows, size, augment=False, flip=False):
        self.paths = rows.path.tolist()
        self.targets = rows.identity.factorize(sort=True)[0]
        self.size = size
        self.augment = augment
        self.flip = flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        rgb = np.array(square(load_image(self.paths[index]), self.size))
        if self.flip or (self.augment and torch.rand(()).item() < 0.5):
            rgb = rgb[:, ::-1].copy()
        return torch.from_numpy(rgb).permute(2, 0, 1), int(self.targets[index])


def normalize(images):
    x = images.to("cuda", non_blocking=True, dtype=torch.float32).div_(255)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / sd


def arcface(embedding, targets, prototypes):
    # Three subcenters per identity, with a fixed angular margin.
    cosine = F.normalize(embedding.float()) @ F.normalize(prototypes).T
    cosine = cosine.reshape(len(embedding), -1, 3).amax(dim=2).clamp(-0.9999, 0.9999)
    selected = cosine.gather(1, targets[:, None])
    return F.cross_entropy(
        30 * cosine.scatter(1, targets[:, None], (selected.acos() + 0.5).cos()), targets
    )


def semihard_triplet(embedding, targets):
    features = F.normalize(embedding.float())
    distance = 1 - features @ features.T
    same = targets[:, None] == targets
    positive = same & ~torch.eye(len(targets), device=targets.device, dtype=torch.bool)
    pos = distance.masked_fill(~positive, -1).amax(dim=1)
    semihard = ~same & (distance > pos[:, None])
    neg = distance.masked_fill(~semihard, 2).amin(dim=1)
    neg = torch.where(
        semihard.any(dim=1), neg, distance.masked_fill(same, 2).amin(dim=1)
    )
    return F.relu(pos - neg + 0.20).mean()


def triplet_batches(targets, rng):
    groups = [np.flatnonzero(targets == y) for y in np.unique(targets)]
    groups = [indices for indices in groups if len(indices) >= 2]
    for _ in range(max(20, len(targets) // 16)):
        chosen = rng.choice(len(groups), size=8, replace=False)
        yield np.concatenate(
            [rng.choice(groups[i], size=2, replace=False) for i in chosen]
        ).tolist()


def fit_miew(kind, gallery):
    path = OUTPUT / "weights" / f"{kind}.pt"
    if path.exists():
        return path
    model = Miew().cuda().eval().requires_grad_(False)
    for module in (model.backbone.blocks[-1], model.backbone.conv_head, model.bn):
        module.requires_grad_(True)
    photos = Photos(gallery, TRAIN_SIZE, augment=True)
    prototypes = nn.Parameter(
        torch.randn(gallery.identity.nunique() * 3, 2152, device="cuda") * 0.01
    )
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": parameters, "lr": 5e-5}, {"params": [prototypes], "lr": 0.001}],
        weight_decay=0.0001,
    )
    history = []
    for epoch in range(TRAIN_EPOCHS):
        if kind == SALAMANDER:
            batches = list(
                triplet_batches(photos.targets, np.random.default_rng(SEED + epoch))
            )
            loader = DataLoader(
                photos, batch_sampler=batches, num_workers=4, pin_memory=True
            )
        else:
            loader = DataLoader(
                photos,
                batch_size=16,
                shuffle=True,
                drop_last=True,
                num_workers=4,
                pin_memory=True,
            )
        running = torch.zeros((), device="cuda")
        for x, targets in loader:
            targets = targets.to("cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = model(normalize(x))
            loss = (
                semihard_triplet(features, targets)
                if kind == SALAMANDER
                else arcface(features, targets, prototypes)
            )
            loss.backward()
            optimizer.step()
            running += loss.detach()
        average = float(running / len(loader))
        if not np.isfinite(average):
            raise ValueError(f"Non-finite training loss for {kind}")
        history.append(average)
        print(f"TRAIN {kind} {epoch + 1}/{TRAIN_EPOCHS} loss={average:.4f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    tmp = path.with_suffix(".tmp")
    torch.save(trainable, tmp)
    write_json(
        path.with_suffix(".json"),
        {
            "epochs": TRAIN_EPOCHS,
            "train_size": TRAIN_SIZE,
            "loss": history,
            "gallery_ids": gallery.image_id.tolist(),
        },
    )
    tmp.replace(path)
    return path


def load_global(name):
    if name == "miew":
        return Miew()
    if name == "mega":
        return timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True)
    config = json.loads(DINO.with_name("config.json").read_text())
    model = timm.create_model(
        config["architecture"], pretrained=False, img_size=518, num_classes=0
    )
    numpy_types = [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.Float32DType,
        np.dtypes.Float64DType,
        np.dtypes.Int64DType,
        np.dtypes.UInt32DType,
    ]
    with torch.serialization.safe_globals(numpy_types):
        weights = torch.load(DINO, weights_only=True, map_location="cpu", mmap=True)
    for key in ("state_dict", "model"):
        if key in weights:
            weights = weights[key]
            break
    model.load_state_dict(weights, strict=True)
    return model


def embed(name, model, rows, kind, split, size, flip=False, *, destination=OUTPUT):
    path = destination / "embeddings" / kind / f"{split}_{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["image_ids"].tolist() != rows.image_id.tolist():
                raise ValueError(f"Changed rows for {path}")
        return
    loader = DataLoader(
        Photos(rows, size, flip=flip), batch_size=16, num_workers=4, pin_memory=True
    )
    result = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for photos, _ in loader:
            result.append(F.normalize(model(normalize(photos)).float()).cpu().numpy())
    values = np.concatenate(result)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} features for {kind}")
    atomic_npz(path, vectors=values, image_ids=np.asarray(rows.image_id, dtype=str))
    print(f"FEATURES {kind} {split} {name} {values.shape}", flush=True)


def export_features(views, names):
    # Extract only descriptors consumed by the printed reference configuration.
    for name, kinds, size in (
        ("miew", (LYNX, SALAMANDER, LIZARD), MIEW_SIZE),
        ("mega", (TURTLE, LIZARD), 384),
        ("dino", SPECIES, 518),
    ):
        if name not in names:
            continue
        model = load_global(name).cuda().eval()
        for kind in kinds:
            for split, rows in views[kind].items():
                if len(rows):
                    embed(name, model, rows, kind, split, size)
        del model
        torch.cuda.empty_cache()
    if "miew" in names:
        for kind in (LYNX, SALAMANDER, TURTLE):
            model = Miew().cuda().eval()
            weights = torch.load(OUTPUT / "weights" / f"{kind}.pt", weights_only=True)
            model.load_state_dict(weights, strict=False)
            for split, rows in views[kind].items():
                size = 440 if kind == TURTLE else MIEW_SIZE
                embed("miew_ft", model, rows, kind, split, size)
                if kind == TURTLE and split != "gallery":
                    embed("miew_ft_flip", model, rows, kind, split, size, flip=True)
            del model
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part", choices=("train", "miew", "mega", "dino", "all"), default="all"
    )
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    _, _, views = splits()
    if args.part in ("train", "all"):
        for kind in (LYNX, SALAMANDER, TURTLE):
            fit_miew(kind, views[kind]["gallery"])
    if args.part != "train":
        export_features(
            views, ("miew", "mega", "dino") if args.part == "all" else (args.part,)
        )


if __name__ == "__main__":
    main()
