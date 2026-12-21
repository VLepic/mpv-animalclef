"""Match the published MiewID schedules on the existing local gallery split."""

from __future__ import annotations

import argparse
import math
import time
from contextlib import contextmanager, nullcontext

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from pytorch_metric_learning.samplers import MPerClassSampler
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter, RandomAffine, RandomHorizontalFlip
from wildlife_tools.train.objective import TripletLoss

from experiments.hsu_reproduction.data import (
    ALIGNED,
    LYNX,
    SALAMANDER,
    load_image,
    splits,
    square,
)
from experiments.hsu_reproduction.features import Miew, embed, normalize
from baseline.features import write_json

SIZE = 512
SEED = 42
WARMUP_EPOCHS = 3
LYNX_EPOCHS = 25
SALAMANDER_EPOCHS = 30


class TrainingPhotos(Dataset):
    def __init__(self, rows, kind, augment=False):
        self.paths = rows.path.tolist()
        self.targets = rows.identity.factorize(sort=True)[0]
        self.kind = kind
        self.augment = augment
        self.jitter = ColorJitter(0.1, 0.1, 0.1)
        self.affine = RandomAffine(15, translate=(0.25, 0.25), scale=(0.8, 1.2))
        self.flip = RandomHorizontalFlip(0.5)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = load_image(self.paths[index])
        if self.kind == SALAMANDER:
            image = square(image, SIZE)
            if self.augment:
                image = self.jitter(self.flip(image))
        else:
            if self.augment and torch.rand(()).item() < 0.5:
                rgb = np.array(image)
                h, w = rgb.shape[:2]
                cv2.fillConvexPoly(
                    rgb,
                    np.array(
                        [[0, 0], [round(0.3 * w), 0], [0, round(0.25 * h)]],
                        dtype=np.int32,
                    ),
                    (255, 255, 255),
                )
                image = Image.fromarray(rgb)
            image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            if self.augment:
                if torch.rand(()).item() < 0.5:
                    variant = int(torch.randint(3, ()).item())
                    if variant == 0:
                        image = ImageEnhance.Sharpness(image).enhance(1.5)
                    elif variant == 1:
                        image = ImageOps.grayscale(image).convert("RGB")
                    else:
                        lab = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2LAB)
                        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[..., 0])
                        image = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
                if torch.rand(()).item() < 0.5:
                    image = self.affine(image)
                image = self.jitter(image)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1), int(
            self.targets[index]
        )


class AdaptiveArcFace(nn.Module):
    def __init__(self, frequencies):
        super().__init__()
        spread = frequencies.astype(np.float32) ** (-0.25)
        margins = 0.2 + 0.3 * (spread - spread.min()) / max(
            float(np.ptp(spread)), 1e-12
        )
        self.register_buffer("margins", torch.from_numpy(margins))
        self.prototypes = nn.Parameter(torch.empty(len(frequencies) * 3, 2152))
        nn.init.uniform_(self.prototypes, -1 / math.sqrt(2152), 1 / math.sqrt(2152))

    def forward(self, features, target):
        logits = F.linear(F.normalize(features.float()), F.normalize(self.prototypes))
        cosine = (
            logits.reshape(len(features), -1, 3).amax(dim=-1).clamp(-0.999999, 0.999999)
        )
        selected = cosine.gather(1, target[:, None])
        margin = self.margins[target, None]
        arc = (selected.acos() + margin).cos()
        angle_limit = math.pi - margin
        changed = torch.where(
            selected > angle_limit.cos(), arc, selected - angle_limit.sin() * margin
        )
        return F.cross_entropy(30 * cosine.scatter(1, target[:, None], changed), target)


def configure_rows(gallery, kind):
    usable = gallery.loc[gallery.identity.duplicated(keep=False)]
    if kind == SALAMANDER:
        return usable, usable
    shuffled = np.random.default_rng(SEED).permutation(usable.identity.unique())
    validation = usable.identity.isin(shuffled[: round(0.2 * len(shuffled))])
    return usable.loc[~validation], usable.loc[validation]


def learning_rate(epoch):
    if epoch < 3:
        return 1e-6 + (1e-4 - 1e-6) * epoch / 3
    return 1e-6 + (1e-4 - 1e-6) * 0.9 ** max(0, epoch - 8)


def validation_score(model, loader, kind):
    model.eval()
    vectors, labels = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for images, targets in loader:
            embedding = model(
                normalize(images).contiguous(memory_format=torch.channels_last)
            )
            vectors.append(F.normalize(embedding.float()).cpu().numpy())
            labels.append(targets.numpy())
    features = np.concatenate(vectors)
    identities = np.concatenate(labels)
    sim = features @ features.T
    np.fill_diagonal(sim, -np.inf)
    if kind == LYNX:
        return float((identities[sim.argmax(axis=1)] == identities).mean())
    distance = (1 - np.maximum(sim, 0)).astype(np.float32)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    best = -1.0
    for size in (2, 3, 4, 5, 6):
        for samples in range(1, min(size, 4)):
            clusters = HDBSCAN(
                metric="precomputed",
                min_cluster_size=size,
                min_samples=samples,
                copy=True,
            ).fit_predict(distance)
            noise = clusters < 0
            clusters[noise] = clusters.max() + 1 + np.arange(noise.sum())
            best = max(best, float(adjusted_rand_score(identities, clusters)))
    return best


def save_weights(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@contextmanager
def preserve_running_stats(stage):
    saved = []
    for block in stage.modules():
        if (
            isinstance(block, nn.modules.batchnorm._BatchNorm)
            and block.running_mean is not None
        ):
            buffers = (block.running_mean, block.running_var, block.num_batches_tracked)
            saved.append((block, buffers))
            block.running_mean, block.running_var, block.num_batches_tracked = (
                b.clone() for b in buffers
            )
    try:
        yield
    finally:
        for block, buffers in saved:
            block.running_mean, block.running_var, block.num_batches_tracked = buffers


def training_forward(model, images, checkpointed):
    photos = normalize(images).contiguous(memory_format=torch.channels_last)
    if not checkpointed:
        return model(photos)
    backbone = model.backbone
    x = backbone.bn1(backbone.conv_stem(photos))
    for stage in backbone.blocks:
        x = checkpoint(
            stage,
            x,
            use_reentrant=False,
            context_fn=lambda stage=stage: (
                nullcontext(),
                preserve_running_stats(stage),
            ),
        )
    x = backbone.bn2(backbone.conv_head(x))
    return model.bn(backbone.forward_head(x))


def fit(kind, gallery):
    folder = ALIGNED / "weights"
    folder.mkdir(exist_ok=True, parents=True)
    best_path = folder / f"{kind}.pt"
    progress_path = folder / f"{kind}_resume.pt"
    report_path = folder / f"{kind}.json"
    warmup = WARMUP_EPOCHS if kind == LYNX else 0
    epochs = LYNX_EPOCHS if kind == LYNX else SALAMANDER_EPOCHS
    if best_path.exists() and report_path.exists():
        import json

        if json.loads(report_path.read_text()).get("completed"):
            return best_path
    model = Miew().to("cuda", memory_format=torch.channels_last)
    train, val = configure_rows(gallery, kind)
    photos = TrainingPhotos(train, kind, augment=True)
    valid_loader = DataLoader(
        TrainingPhotos(val, kind), batch_size=16, num_workers=4, pin_memory=True
    )
    target = (
        AdaptiveArcFace(np.bincount(photos.targets))
        if kind == LYNX
        else TripletLoss(margin=0.2, mining="semihard", distance="cosine")
    ).cuda()
    print(
        f"TRAIN {kind} rows={len(train)} validation_rows={len(val)} size={SIZE} epochs={warmup}+{epochs}",
        flush=True,
    )
    history = []
    start = 0
    best = -1.0
    selected = None
    phase = None
    resumed = None
    if progress_path.exists():
        resumed = torch.load(progress_path, weights_only=True, map_location="cpu")
        model.load_state_dict(resumed["model"])
        target.load_state_dict(resumed["loss"])
        history = resumed["history"]
        start, best, selected = len(history), resumed["best"], resumed["selected_epoch"]
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(start, warmup + epochs):
        started = time.monotonic()
        frozen = epoch < warmup
        if phase != frozen:
            model.requires_grad_(not frozen)
            params = [p for p in model.parameters() if p.requires_grad] + list(
                target.parameters()
            )
            opt = torch.optim.Adam(params, lr=1e-6 if kind == LYNX else 1e-4)
            if resumed and phase is None and resumed["frozen"] == frozen:
                opt.load_state_dict(resumed["optimizer"])
                scaler.load_state_dict(resumed["scaler"])
            if epoch == warmup and warmup:
                best = -1.0
            phase = frozen
        number = epoch - warmup if not frozen else epoch
        lr = (
            learning_rate(number)
            if kind == LYNX
            else 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * epoch / epochs)) / 2
        )
        for group in opt.param_groups:
            group["lr"] = lr
        torch.manual_seed(SEED + epoch)
        np.random.seed(SEED + epoch)
        if kind == SALAMANDER:
            sampler = MPerClassSampler(
                photos.targets, m=4, batch_size=32, length_before_new_iter=len(photos)
            )
            loader = DataLoader(
                photos,
                sampler=sampler,
                batch_size=32,
                drop_last=True,
                num_workers=4,
                pin_memory=True,
            )
        else:
            loader = DataLoader(
                photos,
                batch_size=8,
                shuffle=True,
                drop_last=True,
                num_workers=4,
                pin_memory=True,
            )
        model.train()
        total = torch.zeros((), device="cuda")
        zero = torch.zeros((), device="cuda", dtype=torch.int64)
        torch.cuda.reset_peak_memory_stats()
        for images, labels in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output = training_forward(
                    model, images, checkpointed=kind == SALAMANDER
                )
            loss = target(output.float(), labels.to("cuda", non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach()
            zero += loss.detach() == 0
        loss = float(total / len(loader))
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite loss for {kind}")
        score = validation_score(model, valid_loader, kind)
        if score > best:
            best, selected = score, epoch + 1
            save_weights(best_path, model.state_dict())
        history.append(
            {
                "epoch": epoch + 1,
                "frozen": frozen,
                "loss": loss,
                "zero_batches": int(zero),
                "score": score,
                "lr": lr,
                "seconds": time.monotonic() - started,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
        )
        if (epoch + 1) % 5 == 0 or epoch + 1 in (warmup, warmup + epochs):
            save_weights(
                progress_path,
                {
                    "model": model.state_dict(),
                    "loss": target.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "frozen": frozen,
                    "history": history,
                    "best": best,
                    "selected_epoch": selected,
                },
            )
        write_json(
            report_path,
            {
                "completed": epoch + 1 == warmup + epochs,
                "train_ids": train.image_id.tolist(),
                "selection_ids": val.image_id.tolist(),
                "metric": "rank1" if kind == LYNX else "train_ari",
                "selected_epoch": selected,
                "best": best,
                "history": history,
            },
        )
        print(
            f"{kind} ep={epoch + 1}/{warmup + epochs} loss={loss:.5f} score={score:.5f} best={best:.5f} {history[-1]['seconds']:.1f}s",
            flush=True,
        )
    return best_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=(LYNX, SALAMANDER, "both"), default="both")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    _, _, views = splits()
    kinds = (SALAMANDER, LYNX) if args.species == "both" else (args.species,)
    for kind in kinds:
        checkpoint = fit(kind, views[kind]["gallery"])
        model = Miew().cuda().eval()
        model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        for split, rows in views[kind].items():
            embed("miew_ft", model, rows, kind, split, SIZE, destination=ALIGNED)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
