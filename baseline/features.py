"""MegaDescriptor embeddings with an aligned, resumable on-disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    model_id: str = "BVRA/MegaDescriptor-L-384"
    revision: str = "33b3c6f4ee0c386a4126cc3dcd23843920613fa1"
    image_size: int = 384
    precision: str = "bf16"
    # Follow the model card's explicit transform, rather than the conflicting
    # ImageNet statistics in the upstream config.json.
    preprocessing: str = "rgb-resize-bilinear-384-mean0.5-std0.5-v1"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_metadata(data_root: Path):
    """Keep identifiers as strings, including leading zeroes."""
    metadata = pd.read_csv(data_root / "metadata.csv", dtype="string").fillna("")
    sample = pd.read_csv(data_root / "sample_submission.csv", dtype="string").fillna("")
    required = {"image_id", "dataset", "identity", "split", "path"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Missing metadata columns: {required - set(metadata.columns)}")
    if metadata.image_id.eq("").any() or metadata.image_id.duplicated().any():
        raise ValueError("Metadata image_id must be unique and nonempty")
    if list(sample.columns) != ["image_id", "cluster"] or sample.image_id.duplicated().any():
        raise ValueError("Invalid sample submission")
    if not set(metadata.split).issubset({"train", "test"}):
        raise ValueError("Unknown split")
    if set(sample.image_id) != set(metadata.loc[metadata.split.eq("test"), "image_id"]):
        raise ValueError("Test IDs differ from sample submission")
    if metadata.loc[metadata.split.eq("train"), "identity"].eq("").any():
        raise ValueError("Training identities must be present")
    root = data_root.resolve()
    # Validate each unique directory once, avoiding repeated ancestor lookups on shfs.
    for relative in metadata.path:
        p = Path(relative)
        if not relative or p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe image path: {relative}")
    for parent in {Path(p).parent for p in metadata.path}:
        if not (root / parent).resolve().is_relative_to(root):
            raise ValueError(f"Image directory escapes data root: {parent}")
    return metadata.reset_index(drop=True), sample


def cache_signature(metadata: pd.DataFrame, config: FeatureConfig) -> str:
    payload = metadata[["image_id", "dataset", "identity", "split", "path"]].to_csv(index=False)
    return hashlib.sha256((payload + json.dumps(asdict(config), sort_keys=True)).encode()).hexdigest()


class Images:
    def __init__(self, metadata, root, transform):
        self.paths = metadata.path.tolist()
        self.ids = metadata.image_id.tolist()
        self.root = root.resolve()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image

        path = self.root / self.paths[index]
        if path.is_symlink() and not path.resolve().is_relative_to(self.root):
            raise ValueError(f"Image symlink escapes data root: {self.ids[index]}")
        try:
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Cannot decode image_id={self.ids[index]} path={path}") from exc


def extract_embeddings(metadata, data_root: Path, output: Path, *, config=None, batch_size=16, workers=8):
    import timm
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms as T

    config = config or FeatureConfig()
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    signature = cache_signature(metadata, config)
    cache_dir = output / "cache" / signature[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / "embeddings.npy"
    manifest_path = cache_dir / "manifest.json"
    if final.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("signature") != signature or manifest.get("status") != "complete":
            raise ValueError("Embedding cache provenance mismatch")
        features = np.load(final, mmap_mode="r", allow_pickle=False)
        if features.shape != (len(metadata), 1536) or not np.isfinite(features).all():
            raise ValueError("Invalid cached embeddings")
        print(f"EMBEDDINGS_CACHE_HIT {final}", flush=True)
        return features, manifest, cache_dir
    if not torch.cuda.is_available():
        raise RuntimeError("This extraction requires CUDA; no CPU fallback is implicit")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable; use --precision fp32")
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    print(f"LOADING_MODEL {config.model_id}@{config.revision}", flush=True)
    model = timm.create_model(f"hf-hub:{config.model_id}@{config.revision}", pretrained=True)
    model.eval().requires_grad_(False).to("cuda")
    transform = T.Compose([
        T.Resize((config.image_size, config.image_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    dataset = Images(metadata, data_root, transform)
    partial = cache_dir / "embeddings.partial.npy"
    progress_path = cache_dir / "progress.json"
    start = 0
    if partial.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get("signature") != signature:
            raise ValueError("Partial cache provenance mismatch")
        start = int(progress["completed"])
        array = np.lib.format.open_memmap(partial, mode="r+")
        if array.shape != (len(metadata), 1536) or not 0 <= start <= len(metadata):
            raise ValueError("Invalid partial cache")
    else:
        array = np.lib.format.open_memmap(partial, mode="w+", dtype="float32", shape=(len(metadata), 1536))
        array[:] = np.nan
    loader = DataLoader(
        Subset(dataset, range(start, len(dataset))), batch_size=batch_size,
        num_workers=workers, pin_memory=True, shuffle=False,
        **({"prefetch_factor": 2, "persistent_workers": True} if workers else {}),
    )
    cursor = start
    started = time.monotonic()
    last_flush = start
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.precision == "bf16"):
                value = model(batch.to("cuda", non_blocking=True))
            value = torch.nn.functional.normalize(value.float(), dim=1).cpu().numpy()
            if value.shape[1] != 1536 or not np.isfinite(value).all():
                raise RuntimeError("Non-finite or unexpected model output")
            array[cursor:cursor + len(value)] = value
            cursor += len(value)
            if cursor - last_flush >= 256 or cursor == len(metadata):
                array.flush()
                write_json(progress_path, {"signature": signature, "completed": cursor})
                speed = (cursor - start) / max(time.monotonic() - started, 1e-6)
                print(f"EXTRACT {cursor}/{len(metadata)} {speed:.2f} images/s ETA={(len(metadata)-cursor)/max(speed,1e-6):.0f}s", flush=True)
                last_flush = cursor
    if not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4):
        raise RuntimeError("Embeddings are not finite L2-normalized vectors")
    del array
    os.replace(partial, final)
    metadata.to_csv(cache_dir / "rows.csv", index=False)
    manifest = {
        "status": "complete", "signature": signature, "config": asdict(config),
        "shape": [len(metadata), 1536], "dtype": "float32", "l2_normalized": True,
        "torch": torch.__version__, "timm": timm.__version__,
        "device": torch.cuda.get_device_name(),
        "elapsed_this_run_seconds": round(time.monotonic() - started, 2),
        "pretraining_overlap_caveat": "MegaDescriptor used public wildlife re-ID datasets. Exact overlap with competition images has not been audited; local scores are not evidence of unseen-pretraining generalization.",
    }
    write_json(manifest_path, manifest)
    del model, loader
    torch.cuda.empty_cache()
    print(f"EMBEDDINGS_COMPLETE {final}", flush=True)
    return np.load(final, mmap_mode="r", allow_pickle=False), manifest, cache_dir


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/baseline"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    metadata, _ = read_metadata(args.data_root)
    extract_embeddings(metadata, args.data_root, args.output, config=FeatureConfig(precision=args.precision), batch_size=args.batch_size, workers=args.workers)


if __name__ == "__main__":
    main()
