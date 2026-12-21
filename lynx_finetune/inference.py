"""Load the pinned backbone plus a validated or final lynx checkpoint."""

from pathlib import Path

import timm
import torch

from .core import Config, configure_trainable, frozen_digest, load_trainable


def load_encoder(checkpoint_path, device="cuda"):
    path = Path(checkpoint_path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = Config(**saved["config"])
    model = timm.create_model(f"hf-hub:{config.model_id}@{config.revision}", pretrained=True, num_classes=0)
    configure_trainable(model)
    if frozen_digest(model) != saved["frozen_digest"]:
        raise ValueError("Pinned frozen backbone differs from checkpoint provenance")
    load_trainable(model, saved)
    model.eval().requires_grad_(False).to(device)
    return model, {key: value for key, value in saved.items() if key not in {"weights", "objective", "optimizer", "rng_cpu", "rng_cuda"}}
