"""Measured record, diagnostic figures and notebook outputs for method 18."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from baseline.features import write_json
from lynx_experiments.common import ROOT, inputs, verify_protected

PREFIX = "lynx-lightglue-ft-"


def figures(output, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    frame = pd.read_csv(output / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axes,
        ["holdout_ari", "known_top1_accuracy", "known_knn_accuracy"],
        ["Holdout ARI", "Known 1-NN accuracy", "Known selected-k accuracy"],
    ):
        labels = (
            ["Current AMP", "Original FP32", "Adapted FP32"]
            if len(frame) == 3
            else ["Current WildFusion", "Fine-tuned LightGlue"]
        )
        colors = (
            ["#657c97", "#a28cbb", "#35907b"]
            if len(frame) == 3
            else ["#657c97", "#35907b"]
        )
        bars = ax.bar(labels, frame[key], color=colors)
        ax.set(title=title, ylim=(-0.02, 1.05))
        ax.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, frame[key]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.4f}",
                ha="center",
            )
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    history = pd.read_csv(output / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.epoch, history.train_nll, marker="o")
    axes[0].set(title="Synthetic geometric assignment NLL", xlabel="Epoch")
    axes[1].plot(history.epoch, history.tuning_ari, marker="o", label="Adapted matcher")
    axes[1].axhline(
        metrics["variants"]["current"]["tuning_ari"],
        linestyle="--",
        label="Current WildFusion",
    )
    axes[1].axvline(
        metrics["best_epoch"],
        linestyle=":",
        color="#35907b",
        label="Selected trained epoch",
    )
    axes[1].set(title="Checkpoint selection: tuning ARI only", xlabel="Epoch")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    folder = output / "training_pairs/epoch01"
    arrays = {
        name: np.load(folder / f"{name}.npy", mmap_mode="r")
        for name in ["keypoints", "matches", "counts"]
    }
    examples = [
        e
        for e in json.loads((folder / "examples.json").read_text())
        if e["positive_matches"] >= metrics["config"]["minimum_positive_matches"]
    ]
    fig, axes = plt.subplots(
        len(examples), 1, figsize=(12, 5 * len(examples)), squeeze=False
    )
    for ax, example in zip(axes.ravel(), examples):
        index = example["pair"]
        canvas = Image.new("RGB", (1024, 512))
        for view in range(2):
            with Image.open(folder / f"example{index}_view{view}.png") as im:
                canvas.paste(im, (view * 512, 0))
        ax.imshow(canvas)
        labels = arrays["matches"][index, 0, : int(arrays["counts"][index, 0])]
        selected = np.flatnonzero(labels >= 0)
        selected = (
            selected[
                np.linspace(0, len(selected) - 1, min(30, len(selected)), dtype=int)
            ]
            if len(selected)
            else selected
        )
        for left in selected:
            p = arrays["keypoints"][index, 0, left]
            q = arrays["keypoints"][index, 1, labels[left]]
            ax.plot(
                [p[0], q[0] + 512], [p[1], q[1]], color="#57e5ab", lw=0.65, alpha=0.75
            )
            ax.scatter([p[0], q[0] + 512], [p[1], q[1]], s=5, c="#57e5ab")
        ax.set_title(
            f"Gallery image {example['image_id']} / {example['positive_matches']} true foreground matches; up to 30 shown",
            fontsize=10,
        )
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "synthetic_examples.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    data, _, _, _, paths = inputs()
    by_id = data.set_index("image_id")
    path_by_id = dict(zip(data.image_id, map(str, paths)))
    before = pd.read_csv(output / "current_holdout.csv", dtype="string").set_index(
        "image_id"
    )
    after = pd.read_csv(output / "finetuned_holdout.csv", dtype="string").set_index(
        "image_id"
    )
    known = set(data.loc[data.role.eq("gallery"), "identity"])
    groups = {"improved": [], "degraded": [], "unchanged": []}
    for image_id, row in after.iterrows():
        if row.identity not in known:
            continue
        old_good = (
            by_id.loc[before.loc[image_id, "nearest_image_id"], "identity"]
            == row.identity
        )
        new_good = by_id.loc[row.nearest_image_id, "identity"] == row.identity
        label = (
            "improved"
            if new_good and not old_good
            else "degraded"
            if old_good and not new_good
            else "unchanged"
        )
        groups[label].append(image_id)
    chosen = [(name, i) for name in groups for i in sorted(groups[name])[:2]][:6]
    fig, axes = plt.subplots(
        len(chosen), 3, figsize=(12, 2.7 * len(chosen)), squeeze=False
    )
    for row_axes, (label, image_id) in zip(axes, chosen):
        names = [
            image_id,
            before.loc[image_id, "nearest_image_id"],
            after.loc[image_id, "nearest_image_id"],
        ]
        for ax, name, title in zip(
            row_axes,
            names,
            [f"{label}: query", "Current WildFusion NN", "Fine-tuned LightGlue NN"],
        ):
            with Image.open(path_by_id[name]) as im:
                ax.imshow(ImageOps.contain(im.convert("RGB"), (550, 380)))
            ax.set_title(f"{title}\n{name} / {by_id.loc[name, 'identity']}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "retrieval_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def records(output, metrics):
    date = (
        datetime.fromisoformat(metrics["finished_utc"])
        .astimezone(ZoneInfo("Europe/Prague"))
        .date()
        .isoformat()
    )
    year, month, day = map(int, date.split("-"))
    cfg = metrics["config"]
    current = metrics["variants"]["current"]
    adapted = metrics["variants"]["finetuned"]
    delta = adapted["ari"] - current["ari"]
    rows_text = "\n".join(
        f"| {v['label']} | {v['tuning_ari']:.6f} | {v['ari']:.6f} | {100 * v['known_top1_accuracy']:.2f} % | {100 * v['known_knn_accuracy']:.2f} % |"
        for v in metrics["variants"].values()
    )
    precision_note = ""
    if "current_fp32" in metrics["variants"]:
        control = metrics["variants"]["current_fp32"]
        precision_note = f"**FP32 kontrola:** původní a dotrénované váhy se navíc porovnávají ve stejné plné přesnosti; změna ARI samotných vah proti FP32 kontrole **{adapted['ari'] - control['ari']:+.6f}**. Kontrola má stejné body, kandidáty a tuning. Původní reference používá AMP; nový matcher přešel do FP32 po numerické kontrole.\n"
    text = f"""# 18 – Rysi: fine-tuning LightGlue se zamraženým ALIKED

**Datum:** {date}. **Stav:** změřeno.

**Metoda:** z původního LightGlue se dotrénují pouze poslední tři transformerové bloky (6–8) a finální přiřazovací vrstva. ALIKED-n16 i validační MegaDescriptor zůstávají pevné. Základní WildFusion, body, předvýběr top 100, confidence 0.65 a pravidla kNN/clusteringu jsou shodná s metodou 15.
**Trénovací data:** pouze původní galerie 1256 obrázků / 47 identit; {cfg["pairs_per_epoch"]} dvojic na epochu, vyvážené identity. Druhý pohled vzniká známou homografií (rotace ±15°, scale 0.85–1.15, posun 6 %, perspektivní posun rohů 3.5 %) a změnou jasu/kontrastu, grayscale/JPEG či zakrytím. Ztráta učí skutečné bodové shody podle transformace, nikoli domnělé shody podle identity. Pro loss se používá maska z pixelů SAM výřezu s hodnotou >2, erodovaná jádrem 5×5 pixelů; pozadí a umělá hrana se ignorují. Dvojice s méně než osmi pravdivými shodami se přeskočí.
**Loss a optimalizace:** vyvážená NLL shod / nepřiřazených bodů, pozitivní odchylka <3 px, negativní >6 px, pásmo mezi nimi se ignoruje. FP32, AdamW LR {cfg["learning_rate"]}, warmup 20 update a cosine plán na 6 epoch do 0.2 původního LR, accumulation {cfg["accumulation"]}, max. {cfg["epochs"]} epoch, patience {cfg["patience"]}, seed {cfg["seed"]}.
**Výběr:** dokončeno {metrics["completed_epochs"]} epoch; nejlepší dotrénovaná epocha {metrics["best_epoch"]}. Každá epocha dostává novou kalibraci a prahy pouze z původního tuning (643 snímků). Holdout 1058 (388 známých / 670 nových) se použil jednou po výběru nejlepší dotrénované epochy.

| Varianta | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |
|---|---:|---:|---:|---:|
{rows_text}

**Výsledek:** změna holdout ARI **{delta:+.6f}**; výběr mezi porovnávanými variantami podle tuning: **{metrics["selected_by_tuning"]}**.
{precision_note}\
**Kontroly:** ALIKED zůstal bitově stejný a bez gradientů; zamražená část LightGlue je shodná podle SHA256. Stejná galerie, tuning, holdout i kandidátní páry; soutěžní test nevstoupil do tréninku, kalibrace ani volby checkpointu. Dávkový matcher je ověřen proti nativnímu LightGlue pro nový checkpoint.
**Ostatní datasety:** mloci žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback. Dosavadní submission se skóre 0.36236 je zachovaný; nové Kaggle skóre tohoto kandidáta nemáme.
**Omezení:** jedna konfigurace/seed, opakovaně používaný holdout; syntetická homografie nepokrývá všechny skutečné deformace zvířete.
**Reprodukce:** `python tools/run_lynx_lightglue_finetune.py --detach`; dokončené epochy i párové shody mají obnovitelnou cache.
**Artefakty:** [metriky](../../outputs/lynx_lightglue_finetune/metrics.json), [historie](../../outputs/lynx_lightglue_finetune/history.csv), [checkpoint](../../outputs/lynx_lightglue_finetune/best.pt), [report](../../outputs/lynx_lightglue_finetune/report.md).
**Zdroje:** [LightGlue](https://github.com/cvg/LightGlue), [geometrický dohled a NLL v Glue Factory](https://github.com/cvg/glue-factory).
"""
    (ROOT / "docs/methods/18_rysi_lightglue_finetune.md").write_text(
        text, encoding="utf-8"
    )
    index = ROOT / "docs/methods/README.md"
    lines = [
        line
        for line in index.read_text().splitlines()
        if not line.startswith("| [18 –")
    ]
    lines = [
        re.sub(
            r"^Aktualizováno \d+\. \d+\. \d{4}\.",
            f"Aktualizováno {day}. {month}. {year}.",
            line,
        )
        for line in lines
    ]
    position = next(i for i, line in enumerate(lines) if line.startswith("| [17 –")) + 1
    lines.insert(
        position,
        f"| [18 – Rysi: fine-tuning LightGlue](18_rysi_lightglue_finetune.md) | Rysi | ARI **{adapted['ari']:.4f}**; změna {delta:+.4f} |",
    )
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    main = ROOT / "docs/METHODS_AND_RESULTS.md"
    value = main.read_text()
    start = "<!-- lynx-lightglue-start -->"
    end = "<!-- lynx-lightglue-end -->"
    value = re.sub(
        r"Stav dokumentace: \*\*\d+\. \d+\. \d{4}\*\*",
        f"Stav dokumentace: **{day}. {month}. {year}**",
        value,
        count=1,
    )
    section = f"{start}\n## 14. Rysi: fine-tuning LightGlue\n\nZamražený ALIKED a MegaDescriptor; poslední tři bloky LightGlue se učí ze syntetických geometrických dvojic původní galerie. Nejlepší dotrénovaná epocha {metrics['best_epoch']} podle tuning má na stejném holdoutu ARI **{adapted['ari']:.6f}**, změna **{delta:+.6f}** proti současnému WildFusion. Výběr podle tuning: `{metrics['selected_by_tuning']}`. Ostatní datasety i submission se skóre 0.36236 zůstaly stejné.\n\n[Záznam metody 18](methods/18_rysi_lightglue_finetune.md). Výsledky a ukázky jsou také v notebooku.\n{end}"
    value = (
        re.sub(
            re.escape(start) + r"[\s\S]*?" + re.escape(end), lambda _: section, value
        )
        if start in value
        else value.rstrip() + "\n\n" + section + "\n"
    )
    main.write_text(value, encoding="utf-8")
    report = (
        text
        + "\n![Porovnání](comparison.png)\n![Průběh](training_curves.png)\n![Pravdivé geometrické shody](synthetic_examples.png)\n![Změny sousedů](retrieval_examples.png)\n"
    )
    # Method links above are relative to docs/methods; fix them for this report.
    report = report.replace("../../outputs/lynx_lightglue_finetune/", "")
    (output / "report.md").write_text(report, encoding="utf-8")


def notebook(output):
    import nbformat
    from nbclient import NotebookClient
    from tools.update_lynx_lightglue_notebook import update

    path = ROOT / "notebooks/01_megadescriptor_baseline.ipynb"
    old = nbformat.read(path, as_version=4)
    preserved = {
        cell.id: copy.deepcopy(cell)
        for cell in old.cells
        if not cell.id.startswith(PREFIX)
    }
    backup = (
        path.parent
        / "backups"
        / f"01_before_lightglue_{datetime.now().strftime('%Y%m%dT%H%M%S')}.ipynb"
    )
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(path.read_bytes())
    update(path)
    value = nbformat.read(path, as_version=4)
    NotebookClient(
        value,
        timeout=600,
        kernel_name="mpv",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    value.cells = [preserved.get(cell.id, cell) for cell in value.cells]
    code = [cell for cell in value.cells if cell.cell_type == "code"]
    if any(
        cell.execution_count is None
        or any(item.output_type == "error" for item in cell.outputs)
        for cell in code
    ):
        raise AssertionError("Notebook has unexecuted code or an error")
    nbformat.validate(value)
    nbformat.write(value, path)
    if not all(
        next(c for c in value.cells if c.id == key) == cell
        for key, cell in preserved.items()
    ):
        raise AssertionError("A historical notebook cell changed")
    return {
        "historical_cells_preserved": len(preserved),
        "executed_code_cells": len(code),
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def finalize(output, metrics):
    verify_protected(metrics["protected_artifacts"])
    reference = json.loads((ROOT / "outputs/lynx_wildfusion/metrics.json").read_text())
    original_precision = reference["matching"]["config"]["precision"]
    adapted_precision = metrics["holdout_matching"]["config"]["precision"]
    metrics["inference_precision"] = {
        "current": original_precision,
        "finetuned": adapted_precision,
    }
    if original_precision != adapted_precision:
        subprocess.run(
            [sys.executable, "-u", "-m", "lynx_lightglue.precision_control"],
            cwd=ROOT,
            check=True,
        )
        control = json.loads((output / "precision_control/metrics.json").read_text())
        metrics["variants"] = {
            "current": metrics["variants"]["current"],
            "current_fp32": control,
            "finetuned": metrics["variants"]["finetuned"],
        }
        metrics["selected_by_tuning"] = max(
            metrics["variants"], key=lambda k: metrics["variants"][k]["tuning_ari"]
        )
        rows = [
            {
                "variant": k,
                "label": v["label"],
                "holdout_ari": v["ari"],
                "tuning_ari": v["tuning_ari"],
                "known_top1_accuracy": v["known_top1_accuracy"],
                "known_knn_accuracy": v["known_knn_accuracy"],
                "known_recall_at5_images": v["known_recall_at5_images"],
                **v["parameters"],
            }
            for k, v in metrics["variants"].items()
        ]
        pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
        metrics["precision_control_added_without_holdout_based_trigger"] = True
    write_json(output / "metrics.json", metrics)
    figures(output, metrics)
    records(output, metrics)
    verification = notebook(output)
    data, _, _, _, _ = inputs()
    expected = set(data.loc[data.role.eq("holdout"), "image_id"])
    for filename in ["current_holdout.csv", "finetuned_holdout.csv"]:
        pred = pd.read_csv(output / filename, dtype="string")
        if pred.image_id.duplicated().any() or set(pred.image_id) != expected:
            raise AssertionError("Holdout IDs differ")
    verify_protected(metrics["protected_artifacts"])
    write_json(
        output / "verification.json",
        {
            "status": "passed",
            **verification,
            "same_holdout_verified": True,
            "frozen_aliked_verified": metrics["aliked_frozen_unchanged"],
            "protected_artifacts_unchanged": True,
        },
    )
    write_json(
        output / "status.json",
        {
            "stage": "complete",
            "best_trained_epoch": metrics["best_epoch"],
            "selected_by_tuning": metrics["selected_by_tuning"],
        },
    )
    print("LIGHTGLUE_FINETUNE_COMPLETE", json.dumps(metrics["variants"]), flush=True)
