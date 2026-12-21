"""Training primitives with explicit identity and parameter boundaries."""

from __future__ import annotations

import hashlib
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T


class AlreadyRunningError(RuntimeError):
    """The output directory is locked by another training process."""


@dataclass(frozen=True)
class Config:
    seed: int = 2026
    epochs: int = 12
    patience: int = 4
    min_delta: float = .0001
    batch_size: int = 8
    images_per_identity: int = 2
    accumulation: int = 2
    workers: int = 4
    backbone_lr: float = 1e-5
    objective_lr: float = 1e-3
    weight_decay: float = .01
    arcface_margin: float = .3
    arcface_scale: float = 32.
    warmup_steps: int = 10
    clip_norm: float = 1.
    model_id: str = "BVRA/MegaDescriptor-L-384"
    revision: str = "33b3c6f4ee0c386a4126cc3dcd23843920613fa1"
    preprocessing: str = "rgb-resize-bilinear-384-mean0.5-std0.5-v1"
    training_version: str = "lynx-last-two-blocks-arcface-v1"
    augmentation_policy: str = "mild"


def configuration_payload(config):
    from dataclasses import asdict

    result = asdict(config)
    # Preserve signatures of completed mild-policy experiments exactly.
    if result["augmentation_policy"] == "mild":
        result.pop("augmentation_policy")
    return result


class JPEGDegradation:
    def __call__(self, image):
        quality = int(torch.randint(55, 96, ()).item())
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
            return decoded.convert("RGB")


def transforms(training=False, policy="mild"):
    if policy not in {"mild", "strong_v1"}:
        raise ValueError(f"Unknown augmentation policy: {policy}")
    items = [T.Resize((384, 384), interpolation=T.InterpolationMode.BILINEAR)]
    if training and policy == "mild":
        items += [T.RandomAffine(degrees=5, translate=(.02, .02), scale=(.95, 1.05), fill=0),
            T.ColorJitter(brightness=.15, contrast=.15, saturation=.1), T.RandomGrayscale(p=.1)]
    elif training:
        items += [T.RandomAffine(degrees=10, translate=(.04, .04), scale=(.9, 1.1), fill=0),
            T.ColorJitter(brightness=.25, contrast=.25, saturation=.15), T.RandomGrayscale(p=.2),
            T.RandomApply([T.GaussianBlur(3, sigma=(.1, 1.0))], p=.2),
            T.RandomApply([JPEGDegradation()], p=.25)]
    items += [T.ToTensor()]
    if training and policy == "strong_v1":
        # Erase before normalization, so value=0 remains a truly black occlusion.
        items += [T.RandomErasing(p=.2, scale=(.01, .08), ratio=(.4, 2.5), value=0)]
    return T.Compose([*items, T.Normalize([.5]*3, [.5]*3)])


class Images:
    def __init__(self, data, paths, indices, *, training=False, classes=None, augmentation_policy="mild"):
        self.indices = np.asarray(indices, dtype=int)
        if training and not data.loc[self.indices, "role"].eq("gallery").all():
            raise ValueError("Only frozen gallery rows may enter training")
        self.paths = [Path(paths[i]) for i in self.indices]
        self.transform = transforms(training, augmentation_policy)
        self.labels = [classes[str(data.loc[i, "identity"])] for i in self.indices] if classes is not None else None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            value = self.transform(image.convert("RGB"))
        return (value, self.labels[index]) if self.labels is not None else value


class BalancedBatches:
    """P identities × K independently augmented images; deterministic per epoch."""
    def __init__(self, labels, batch_size, images_per_identity, seed, epoch):
        if images_per_identity < 1 or batch_size % images_per_identity:
            raise ValueError("Batch size must be divisible by images_per_identity")
        self.groups = {label: np.flatnonzero(np.asarray(labels) == label) for label in sorted(set(labels))}
        self.identities_per_batch = batch_size // images_per_identity
        if not self.groups or self.identities_per_batch > len(self.groups):
            raise ValueError("Not enough identities for balanced batches")
        self.k = images_per_identity
        self.batches = math.ceil(len(labels) / batch_size)
        self.seed, self.epoch = seed, epoch

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        identities = list(self.groups)
        for _ in range(self.batches):
            chosen = rng.choice(identities, size=self.identities_per_batch, replace=False)
            batch = []
            for identity in chosen:
                pool = self.groups[identity]
                batch.extend(rng.choice(pool, size=self.k, replace=len(pool) < self.k).tolist())
            yield batch


def configure_trainable(model):
    if len(model.layers) != 4 or len(model.layers[-1].blocks) != 2:
        raise ValueError("Unexpected MegaDescriptor-L-384 architecture")
    names = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith("layers.3.blocks.") or name.startswith("norm.")
        parameter.requires_grad_(enabled)
        if enabled:
            names.append(name)
    if not names:
        raise ValueError("No trainable parameters")
    return names


def training_mode(model):
    # Frozen stages, including stochastic depth, remain in inference mode.
    model.eval()
    model.layers[-1].blocks.train()
    model.norm.train()


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, model, *, metadata, objective=None, optimizer=None):
    payload = {**metadata, "weights": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}}
    if objective is not None:
        payload["objective"] = cpu_tree(objective.state_dict())
    if optimizer is not None:
        payload.update(optimizer=cpu_tree(optimizer.state_dict()), rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all())
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_trainable(model, checkpoint):
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(checkpoint["weights"]) != expected:
        raise ValueError("Checkpoint trainable parameter set differs")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["weights"].items():
            if value.shape != parameters[name].shape:
                raise ValueError(f"Checkpoint shape differs: {name}")
            parameters[name].copy_(value)


def extract(model, data, paths, indices, *, workers=4):
    dataset = Images(data, paths, indices)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=workers, pin_memory=True)
    result = np.full((len(data), 1536), np.nan, dtype="float32")
    cursor = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = model(batch.to("cuda", non_blocking=True))
            value = torch.nn.functional.normalize(value.float(), dim=1).cpu().numpy()
            if value.shape[1] != 1536 or not np.isfinite(value).all():
                raise ValueError("Invalid fine-tuned embeddings")
            rows = dataset.indices[cursor:cursor+len(value)]
            result[rows] = value
            cursor += len(value)
    if cursor != len(indices):
        raise AssertionError("Embedding coverage mismatch")
    return result


def learning_rate_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = min(1., (step-warmup) / max(total-warmup, 1))
    return .05 + .95 * .5 * (1 + math.cos(math.pi * progress))
