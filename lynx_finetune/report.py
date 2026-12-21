"""Measured results, Markdown records and an executed notebook section."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baseline.features import write_json


def figures(output, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    history = pd.read_csv(output / "history.csv")
    control = metrics["variants"]["pretrained"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.epoch, history.train_loss, marker="o", color="#587b95")
    axes[0].set(title="Gallery-only ArcFace training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(history.epoch, history.tuning_ari, marker="o", color="#368a78", label="Fine-tuned")
    axes[1].axhline(control["tuning_ari"], color="#587b95", linestyle="--", label="Pretrained control")
    axes[1].axvline(metrics["best_epoch"], color="#a56b9c", linestyle=":", label="Selected trained epoch")
    axes[1].set(title="Tuning ARI (no holdout curve)", xlabel="Epoch", ylabel="ARI")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    comparison = pd.read_csv(output / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(axes, ["holdout_ari", "known_top1_accuracy", "known_knn_accuracy"],
            ["Holdout ARI", "Known-query 1-NN accuracy", "Known-query selected-k accuracy"]):
        bars = ax.bar(["Pretrained", "Fine-tuned"], comparison[key], color=["#587b95", "#368a78"])
        ax.set(title=title, ylim=(min(-.03, float(comparison[key].min())-.03), 1.07))
        ax.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, comparison[key]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.02, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(output / "variant_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    data = pd.read_csv(output / "frozen_rows.csv", dtype="string").fillna("")
    by_id = data.set_index("image_id")
    paths = json.loads((output / "crop_paths.json").read_text())
    before = pd.read_csv(output / "pretrained_holdout.csv", dtype="string").set_index("image_id")
    after = pd.read_csv(output / "finetuned_holdout.csv", dtype="string").set_index("image_id")
    known_ids = set(data.loc[data.role.eq("gallery"), "identity"])
    chosen = []
    groups = {"improved": [], "degraded": [], "same": []}
    for image_id, row in after.iterrows():
        if row.identity not in known_ids:
            continue
        old_good = by_id.loc[before.loc[image_id, "nearest_image_id"], "identity"] == row.identity
        new_good = by_id.loc[row.nearest_image_id, "identity"] == row.identity
        key = "improved" if new_good and not old_good else "degraded" if old_good and not new_good else "same"
        groups[key].append(image_id)
    for key in ["improved", "degraded", "same"]:
        chosen.extend((key, image_id) for image_id in sorted(groups[key])[:2])
    chosen = chosen[:6]
    fig, axes = plt.subplots(len(chosen), 4, figsize=(14, 2.7*len(chosen)), squeeze=False)
    data_root = Path(json.loads((output / "input_provenance.json").read_text())["data_root"])
    for row_axes, (kind, image_id) in zip(axes, chosen):
        old_id, new_id = before.loc[image_id, "nearest_image_id"], after.loc[image_id, "nearest_image_id"]
        image_paths = [data_root / by_id.loc[image_id, "path"], Path(paths[image_id]), Path(paths[old_id]), Path(paths[new_id])]
        titles = [f"{kind}: query {image_id}", f"SAM query / ID {by_id.loc[image_id, 'identity']}",
            f"Pretrained NN / ID {by_id.loc[old_id, 'identity']}", f"Fine-tuned NN / ID {by_id.loc[new_id, 'identity']}"]
        for ax, path, title in zip(row_axes, image_paths, titles):
            with Image.open(path) as image:
                ax.imshow(ImageOps.contain(image.convert("RGB"), (550, 380)))
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "retrieval_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def record(output, metrics):
    root = Path(__file__).resolve().parents[1]
    before, after = metrics["variants"]["pretrained"], metrics["variants"]["finetuned"]
    cfg, parameters = metrics["config"], after["parameters"]
    lines = ["# 14 – Rysi: fine-tuning MegaDescriptoru", "",
        f"**Datum:** {metrics['finished_utc'][:10]}. **Rozsah:** rysi. **Stav:** změřeno.", "",
        "**Metoda:** stejné SAM RGB výřezy na černém pozadí → MegaDescriptor-L-384; dotrénují se poslední dva bloky a finální LayerNorm pomocí ArcFace. Při inferenci zůstává cosine kNN a average-link clustering.",
        f"**Trénink:** {metrics['training_images']} snímků / {metrics['training_identities']} identit původní galerie. Tuning 643 a holdout 1058 snímků nevstupují do gradientů; epochu vybírá pouze tuning ARI.",
        f"**Konfigurace:** seed {cfg['seed']}, batch {cfg['batch_size']} × accumulation {cfg['accumulation']}, LR backbone {cfg['backbone_lr']}, ArcFace {cfg['objective_lr']}, margin {cfg['arcface_margin']}, scale {cfg['arcface_scale']}; BF16, vyvážené identity a mírné augmentace.",
        f"**Průběh:** {metrics['completed_epochs']} epoch, vybraná trénovaná epocha {metrics['best_epoch']}; max. {cfg['epochs']}, patience {cfg['patience']}. Zamražené váhy zůstaly bitově stejné.", "",
        "| Model | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |", "|---|---:|---:|---:|---:|"]
    for label, value in [("Původní MD se SAM", before), ("Fine-tuned MD se SAM", after)]:
        lines.append(f"| {label} | {value['tuning_ari']:.6f} | **{value['ari']:.6f}** | {100*value['known_top1_accuracy']:.2f} % | {100*value['known_knn_accuracy']:.2f} % |")
    lines += ["", f"**Výsledek:** změna holdout ARI **{after['ari']-before['ari']:+.6f}**. Volba mezi původním a trénovaným modelem podle tuning: **{metrics['selected_by_tuning']}**.",
        f"**Parametry trénovaného modelu:** k={parameters['k']}, známá identita od cosine {parameters['known_min_cosine']}, clustering od {parameters['cluster_min_cosine']}.",
        "**Ostatní datasety:** mloci zachovávají žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback. Předchozí modely, metriky a submission soubory se nepřepisují.",
        "**Omezení:** jedna seed; průzkumné opakované použití stávajícího holdout. Není naměřeno nové Kaggle skóre. Uvedené validační skóre patří modelu trénovanému pouze na galerii.",
        "**Reprodukce:** `python tools/run_lynx_finetune.py --detach`; uložený `last.pt` umožňuje navázat po dokončené epoše.",
        "Zdroj: [metriky](../../outputs/lynx_finetune/metrics.json), [historie](../../outputs/lynx_finetune/history.csv), [report](../../outputs/lynx_finetune/report.md).", ""]
    if metrics.get("final_fit"):
        final = metrics["final_fit"]
        lines += [f"**Finální model:** {final['training_images']} snímků / {final['training_identities']} identit, pevně {final['epochs']} epoch podle již vybrané konfigurace. [Checkpoint](../../outputs/lynx_finetune/final_all_train/model.pt) je připravený k inferenci; vlastní holdout skóre nemá, protože už trénoval i na těchto snímcích.",
            "**Načtení:** `from lynx_finetune.inference import load_encoder`; `model, info = load_encoder('/workspace/outputs/lynx_finetune/final_all_train/model.pt')`.", ""]
    target = root / "docs/methods/14_rysi_finetune_megadescriptor.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    index = root / "docs/methods/README.md"
    text = index.read_text().splitlines()
    text = [line for line in text if not line.startswith("| [14 –")]
    position = next(i for i, line in enumerate(text) if line.startswith("| [13 –")) + 1
    text.insert(position, f"| [14 – Rysi: fine-tuning MD](14_rysi_finetune_megadescriptor.md) | Rysi | ARI {before['ari']:.4f} → **{after['ari']:.4f}** |")
    index.write_text("\n".join(text)+"\n", encoding="utf-8")
    main = root / "docs/METHODS_AND_RESULTS.md"
    marker = "<!-- lynx-finetune -->"
    existing = main.read_text().split(marker)[0].rstrip()
    summary = [marker, "## 10. Rysi: fine-tuning MegaDescriptoru", "",
        f"Poslední dva bloky a LayerNorm se dotrénovaly pouze na 1256 snímcích / 47 identitách galerie; 643 tuning obrázků vybralo epochu {metrics['best_epoch']} a prahy. Holdout se vyhodnotil až poté.", "",
        f"Kontrola SAM + MD: ARI **{before['ari']:.6f}**. Fine-tuned MD: ARI **{after['ari']:.6f}**, změna **{after['ari']-before['ari']:+.6f}**. Tuning vybral variantu `{metrics['selected_by_tuning']}`. Jedna seed a již používaný holdout znamenají průzkumný výsledek, nikoli nezávislý test.", "",
        "Ostatní datasety zachovávají dosavadní nejlepší metody. Původní submission soubory zůstávají stejné. [Krátký záznam](methods/14_rysi_finetune_megadescriptor.md) a [report](../outputs/lynx_finetune/report.md).", ""]
    if metrics.get("final_fit"):
        final = metrics["final_fit"]
        summary += [f"Po uzavření validace byl samostatný finální encoder dotrénován na všech {final['training_images']} označených snímcích / {final['training_identities']} jedincích po pevně {final['epochs']} epochy. Jeho vlastní holdout skóre se neuvádí. Validační checkpoint zůstává zachovaný odděleně.", ""]
    main.write_text(existing+"\n\n"+"\n".join(summary), encoding="utf-8")
    report = ["# Fine-tuning MegaDescriptoru pro rysy", "", *lines[2:], "",
        "![Průběh](training_curves.png)", "![Validace](variant_comparison.png)", "![Shody](retrieval_examples.png)", "",
        "Checkpoint obsahuje jen změněné parametry nad připnutým původním modelem. ArcFace proxy třídy jsou inicializované průměrnými embeddingy jen galerie. Původní zmražené bloky mají vypnutý stochastic depth, dotrénované bloky používají svůj trénovací režim. Není použito horizontální převracení ani agresivní ořez.", "",
        "Nejbližší shody jsou diagnostika 1-NN. Finální k a oba prahy se ladí pro každý encoder na stejném gridu původního tuning. Vyhodnocení zahrnuje známé i nové identity a nevylučuje neúspěšné SAM masky.", "",
        "Zdroje: [Wildlife Tools trénink](https://wildlifedatasets.github.io/wildlife-tools/training/), [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384).", ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


def execute_notebook(output):
    import nbformat
    from nbclient import NotebookClient
    from tools.update_lynx_finetune_notebook import update

    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/01_megadescriptor_baseline.ipynb"
    original = nbformat.read(path, as_version=4)
    preserved = {cell.id: copy.deepcopy(cell) for cell in original.cells if not cell.id.startswith("lynx-ft-")}
    backup = path.parent / "backups" / ("01_before_lynx_finetune_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".ipynb")
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(path.read_bytes())
    update(path)
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=600, kernel_name="mpv", resources={"metadata": {"path": str(root)}}).execute()
    notebook.cells = [preserved.get(cell.id, cell) for cell in notebook.cells]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code)
    assert not any(value.get("output_type") == "error" for cell in code for value in cell.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    return {"executed_code_cells": len(code), "historical_cells_preserved": all(cell == preserved[cell.id] for cell in notebook.cells if cell.id in preserved),
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def finalize(output, metrics):
    root = Path(__file__).resolve().parents[1]
    figures(output, metrics)
    record(output, metrics)
    notebook = execute_notebook(output)
    data = pd.read_csv(output / "frozen_rows.csv", dtype="string")
    expected = set(data.loc[data.role.eq("holdout"), "image_id"])
    for name in ["pretrained", "finetuned"]:
        predictions = pd.read_csv(output / f"{name}_holdout.csv", dtype="string")
        if predictions.image_id.duplicated().any() or set(predictions.image_id) != expected:
            raise AssertionError("Final holdout coverage differs")
    for path, checksum in metrics["protected_artifacts_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != checksum:
            raise AssertionError("A protected dataset artifact changed")
    if metrics.get("final_fit"):
        final_rows = pd.read_csv(output / "final_all_train/training_rows.csv", dtype="string")
        expected_training = set(data.loc[data.split.eq("train"), "image_id"])
        if set(final_rows.image_id) != expected_training or final_rows.image_id.duplicated().any():
            raise AssertionError("Final refit must contain exactly all labelled training images")
        if metrics["final_fit"]["holdout_score_for_this_checkpoint"] is not None:
            raise AssertionError("Final all-train checkpoint cannot have an independent local holdout score")
    verification = {"status": "passed", **notebook, "holdout_coverage_verified": True,
        "non_lynx_artifacts_and_submissions_preserved": True, "frozen_parameters_unchanged": metrics["frozen_parameters_unchanged"],
        "record": str(root / "docs/methods/14_rysi_finetune_megadescriptor.md")}
    write_json(output / "verification.json", verification)
    print("LYNX_FINETUNE_ARTIFACTS_VERIFIED", json.dumps(verification), flush=True)
