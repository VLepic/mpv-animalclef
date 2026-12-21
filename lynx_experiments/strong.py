"""Change augmentation only; retain the original fine-tuning protocol."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from baseline.features import write_json
from lynx_finetune.core import Config
from lynx_finetune.pipeline import run as train
from .common import DATA_ROOT, ROOT, inputs, protected_snapshot, verify_protected


def augmentation_examples(output, data, paths):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import torch
    from lynx_finetune.core import transforms

    chosen = []
    for _, group in data[data.role.eq("gallery")].groupby("orientation", sort=True):
        chosen.append(int(group.sample(n=1, random_state=2026).index[0]))
    chosen = chosen[:6]
    fig, axes = plt.subplots(
        len(chosen), 5, figsize=(13, 2.6 * len(chosen)), squeeze=False
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        mild, strong = transforms(True, "mild"), transforms(True, "strong_v1")
        for row_axes, index in zip(axes, chosen):
            with Image.open(paths[index]) as image:
                source = image.convert("RGB")
            variants = [
                transforms(False)(source),
                mild(source),
                strong(source),
                strong(source),
                strong(source),
            ]
            for ax, value, title in zip(
                row_axes,
                variants,
                ["SAM source", "Current mild", "Strong 1", "Strong 2", "Strong 3"],
            ):
                ax.imshow((value * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy())
                ax.set_title(f"{data.loc[index, 'image_id']} / {title}", fontsize=8)
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "augmentation_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def train_only():
    """A fresh interpreter prevents matcher GPU settings from affecting training."""
    output = ROOT / "outputs/lynx_strong_augmentation"
    return train(
        DATA_ROOT,
        ROOT / "outputs/baseline",
        ROOT / "outputs/animal_sam_ablation",
        output,
        config=Config(augmentation_policy="strong_v1"),
        finalize_report=False,
    )


def run():
    output = ROOT / "outputs/lynx_strong_augmentation"
    output.mkdir(parents=True, exist_ok=True)
    protected = protected_snapshot(output)
    data, split_hash, weak, _, paths = inputs()
    augmentation_examples(output, data, paths)
    subprocess.run(
        [sys.executable, "-u", "-m", "lynx_experiments.strong"], cwd=ROOT, check=True
    )
    metrics = json.loads((output / "metrics.json").read_text())
    if metrics["split_sha256"] != split_hash:
        raise AssertionError("Strong augmentation split changed")
    metrics["experiment"] = "strong"
    metrics["variants"]["mild_finetuned"] = {
        **weak["variants"]["finetuned"],
        "label": "Fine-tuning s mírnými augmentacemi",
    }
    metrics["variants"]["finetuned"]["label"] = "Fine-tuning se silnějšími augmentacemi"
    metrics["variants"] = {
        key: metrics["variants"][key]
        for key in ["pretrained", "mild_finetuned", "finetuned"]
    }
    metrics["selected_by_tuning"] = max(
        metrics["variants"], key=lambda name: metrics["variants"][name]["tuning_ari"]
    )
    metrics["protected_artifacts"] = protected
    metrics["augmentation_comparison"] = (
        "Same seed, gallery, original pretrained initialization, trainable layers, ArcFace, LR, sampler, epoch limit and patience. Only augmentation changes."
    )
    write_json(output / "metrics.json", metrics)
    summaries = []
    for name, value in metrics["variants"].items():
        summaries.append(
            {
                "variant": name,
                "label": value["label"],
                "holdout_ari": value["ari"],
                "known_top1_accuracy": value["known_top1_accuracy"],
                "known_knn_accuracy": value["known_knn_accuracy"],
                "known_recall_at5_images": value["known_recall_at5_images"],
                "tuning_ari": value["tuning_ari"],
                **value["parameters"],
            }
        )
    pd.DataFrame(summaries).to_csv(output / "comparison.csv", index=False)
    verify_protected(protected)
    from .report import finalize

    finalize("strong", output, metrics)
    return metrics


if __name__ == "__main__":
    train_only()
