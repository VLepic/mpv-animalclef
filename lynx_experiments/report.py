"""Independent records and notebook outputs for the two requested experiments."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.features import write_json
from .common import ROOT, inputs, verify_protected

INFO = {
    "wildfusion": (
        15,
        "15_rysi_wildfusion.md",
        "WildFusion pro rysy",
        "lynx-wildfusion-",
    ),
    "strong": (
        16,
        "16_rysi_silnejsi_augmentace.md",
        "Silnější augmentace pro rysy",
        "lynx-strongaug-",
    ),
}


def figures(kind, output, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    comparison = pd.read_csv(output / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = (
        ["MD", "Calibrated MD", "WildFusion"]
        if kind == "wildfusion"
        else ["Pretrained", "Mild FT", "Strong FT"]
    )
    for ax, key, title in zip(
        axes,
        ["holdout_ari", "known_top1_accuracy", "known_knn_accuracy"],
        ["Holdout ARI", "Known-query 1-NN accuracy", "Known-query selected-k accuracy"],
    ):
        bars = ax.bar(labels, comparison[key], color=["#587b95", "#a28cbb", "#368a78"])
        ax.set(
            title=title, ylim=(min(-0.03, float(comparison[key].min()) - 0.03), 1.07)
        )
        ax.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, comparison[key]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.4f}",
                ha="center",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(output / "variant_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    data, _, weak, _, paths = inputs()
    if kind == "wildfusion":
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, (name, record) in zip(axes, metrics["calibration"].items()):
            ax.plot(record["x"], record["y"], color="#368a78")
            ax.set(
                title=name,
                xlabel="Raw similarity",
                ylabel="Calibrated same-ID probability",
                ylim=(-0.02, 1.02),
            )
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / "calibration_curves.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        root = Path(metrics["features"]["root"])
        counts = np.load(root / "counts.npy", mmap_mode="r")
        keypoints = np.load(root / "keypoints.npy", mmap_mode="r")
        chosen = data[data.role.eq("gallery")].sample(n=6, random_state=2026).index
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for ax, index in zip(axes.ravel(), chosen):
            with Image.open(paths[index]) as im:
                ax.imshow(im.convert("RGB"))
            n = int(counts[index])
            points = keypoints[index, :n]
            ax.scatter(points[:, 0], points[:, 1], s=2, c="#54dcdb", alpha=0.7)
            ax.set_title(
                f"{data.loc[index, 'image_id']} / {n} ALIKED points", fontsize=9
            )
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / "feature_examples.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        history = pd.read_csv(output / "history.csv")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.epoch, history.train_loss, marker="o")
        axes[0].set(title="Strong augmentation: gallery loss", xlabel="Epoch")
        axes[1].plot(
            history.epoch, history.tuning_ari, marker="o", label="Strong augmentation"
        )
        axes[1].axhline(
            weak["variants"]["finetuned"]["tuning_ari"],
            linestyle="--",
            label="Mild FT control",
            color="#a28cbb",
        )
        axes[1].axvline(
            metrics["best_epoch"],
            linestyle=":",
            color="#368a78",
            label="Selected epoch",
        )
        axes[1].set(title="Tuning ARI only", xlabel="Epoch")
        axes[1].legend(fontsize=8)
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / "training_curves.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    before = pd.read_csv(
        ROOT / "outputs/lynx_finetune/finetuned_holdout.csv", dtype="string"
    ).set_index("image_id")
    after = pd.read_csv(
        output
        / (
            "wildfusion_holdout.csv"
            if kind == "wildfusion"
            else "finetuned_holdout.csv"
        ),
        dtype="string",
    ).set_index("image_id")
    by_id = data.set_index("image_id")
    path_by_id = dict(zip(data.image_id, map(str, paths)))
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
        key = (
            "improved"
            if new_good and not old_good
            else "degraded"
            if old_good and not new_good
            else "unchanged"
        )
        groups[key].append(image_id)
    chosen = [
        (key, image_id) for key in groups for image_id in sorted(groups[key])[:2]
    ][:6]
    fig, axes = plt.subplots(
        len(chosen), 3, figsize=(12, 2.7 * len(chosen)), squeeze=False
    )
    for row_axes, (kind_label, image_id) in zip(axes, chosen):
        ids = [
            image_id,
            before.loc[image_id, "nearest_image_id"],
            after.loc[image_id, "nearest_image_id"],
        ]
        titles = [f"{kind_label}: query", "Current mild-FT NN", "New method NN"]
        for ax, name, title in zip(row_axes, ids, titles):
            with Image.open(path_by_id[name]) as im:
                ax.imshow(ImageOps.contain(im.convert("RGB"), (550, 380)))
            ax.set_title(
                f"{title}\n{name} / ID {by_id.loc[name, 'identity']}", fontsize=8
            )
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "retrieval_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def records(kind, output, metrics):
    number, filename, title, _ = INFO[kind]
    lines = [
        f"# {number} – {title}",
        "",
        f"**Datum:** {metrics['finished_utc'][:10]}. **Rozsah:** rysi. **Stav:** změřeno.",
        "",
    ]
    if kind == "wildfusion":
        lines += [
            "**Metoda:** validační MegaDescriptor z metody 14 + ALIKED-n16 / LightGlue; oficiální WildFusion průměruje dvě isotonic-kalibrovaná skóre. Finální encoder na 77 identitách se k validaci nepoužil.",
            f"**Parametry:** 512 bodů, delší strana 512 px, confidence 0.65, top 100 kandidátů query–gallery a query–query; celkem {metrics['pairs']} unikátních párů. Nepočítané lokální páry mají explicitně 0 shod.",
            "**Kalibrace:** pouze původní tuning query–gallery a tuning query–query; bez spline interpolace. K a pravděpodobnostní prahy se následně vybírají na stejném tuning. Holdout se nepoužil k fitu ani ladění.",
            "**Kontroly:** samostatná varianta kalibrovaného MD odděluje vliv kalibrace od přidaných lokálních shod; dávkovaný matcher je ověřen proti nativnímu LightGlue v FP32 i produkčním AMP.",
        ]
    else:
        lines += [
            "**Metoda:** dotrénování stejných posledních dvou bloků MD + LayerNorm, stejný ArcFace, seed, LR, vyvážený sampler a předtrénovaná inicializace jako metoda 14. Mění se pouze augmentace; nejde o pokračování z dotrénovaného modelu.",
            "**Silnější politika:** affine ±10° / 4 % / scale 0.9–1.1; jas/kontrast 25 %, sytost 15 %, grayscale 20 %; blur p=0.2, JPEG p=0.25 a kvalita 55–95, erase p=0.2 a plocha 1–8 %. Bez flipu; tuning a holdout bez augmentací.",
            f"**Trénink:** pouze 1256 snímků / 47 identit galerie, batch 8 × accumulation 2, max. 12 epoch a patience 4. Dokončeno {metrics['completed_epochs']} epoch, podle tuning vybraná epocha {metrics['best_epoch']}.",
            "**Kontroly:** původní mírně augmentovaný fine-tuning i předtrénovaný MD zůstávají samostatné reference. Zamražené parametry jsou bitově stejné.",
        ]
    lines += [
        "**Validace:** přesně původních 1256 referencí / 643 tuning / 1058 holdout (388 známých, 670 nových dotazů).",
        "",
        "| Varianta | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |",
        "|---|---:|---:|---:|---:|",
    ]
    for value in metrics["variants"].values():
        lines.append(
            f"| {value['label']} | {value['tuning_ari']:.6f} | **{value['ari']:.6f}** | {100 * value['known_top1_accuracy']:.2f} % | {100 * value['known_knn_accuracy']:.2f} % |"
        )
    candidate = "wildfusion" if kind == "wildfusion" else "finetuned"
    reference = "current_md" if kind == "wildfusion" else "mild_finetuned"
    delta = (
        metrics["variants"][candidate]["ari"] - metrics["variants"][reference]["ari"]
    )
    lines += [
        "",
        f"**Výsledek:** změna ARI proti dosavadnímu mírnému fine-tuningu **{delta:+.6f}**. Varianta vybraná podle tuning: **{metrics['selected_by_tuning']}**.",
    ]
    if kind == "wildfusion":
        local_delta = (
            metrics["variants"]["wildfusion"]["ari"]
            - metrics["variants"]["calibrated_md"]["ari"]
        )
        coverage = metrics["candidate_coverage"]["holdout"]
        lines += [
            f"**Interpretace:** samotná kalibrace MD přináší velkou část zlepšení; lokální shody navíc proti kalibrovanému MD přidávají ARI **{local_delta:+.6f}**. kNN známých s WildFusion dosahuje {100 * metrics['variants']['wildfusion']['known_knn_accuracy']:.2f} %.",
            f"**Pokrytí rozpočtu:** správná identita je v předvýběru u {coverage['known_true_identity_in_shortlist']} / {coverage['known_queries']} známých dotazů; předvýběr obsahuje {100 * coverage['positive_query_pair_recall']:.2f} % všech pozitivních query–query párů. Tyto hodnoty jsou následná diagnostika, ne nové ladění rozpočtu.",
            "**Zdroje:** [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/), [ALIKED / LightGlue](https://github.com/cvg/LightGlue).",
        ]
    else:
        lines += [
            "**Interpretace:** lepší tuning i přesnost známých identit se nepřenesly do vyššího holdout ARI. Silnější politika nenahrazuje dosavadní mírný fine-tuning; její checkpoint zůstává samostatným experimentem.",
        ]
    lines += [
        "**Ostatní datasety:** mloci žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback; jejich artefakty i dosavadní submission soubory zůstaly podle SHA256 nezměněné.",
        "**Omezení:** průzkumné opakované použití stejného holdoutu; jedna konfigurace/seed. Není naměřeno nové Kaggle skóre a případné zlepšení se na ně nedá přímo převést.",
        f"**Reprodukce:** `python tools/run_lynx_experiments.py --only {kind} --detach`.",
        f"Zdroj: [metriky](../../{output.relative_to(ROOT).as_posix()}/metrics.json), [report](../../{output.relative_to(ROOT).as_posix()}/report.md), [porovnání](../../{output.relative_to(ROOT).as_posix()}/comparison.csv).",
        "",
    ]
    target = ROOT / "docs/methods" / filename
    target.write_text("\n".join(lines), encoding="utf-8")
    index = ROOT / "docs/methods/README.md"
    index_lines = index.read_text().splitlines()
    index_lines = [
        line for line in index_lines if not line.startswith(f"| [{number} –")
    ]
    positions = [
        i for i, line in enumerate(index_lines) if re.match(r"\| \[\d+ –", line)
    ]
    later_positions = [
        i
        for i in positions
        if int(re.match(r"\| \[(\d+) –", index_lines[i]).group(1)) > number
    ]
    index_lines.insert(
        min(later_positions) if later_positions else max(positions) + 1,
        f"| [{number} – {title}]({filename}) | Rysi | ARI **{metrics['variants'][candidate]['ari']:.4f}**; změna {delta:+.4f} |",
    )
    index.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    main = ROOT / "docs/METHODS_AND_RESULTS.md"
    text = main.read_text()
    start = f"<!-- lynx-{kind}-start -->"
    end = f"<!-- lynx-{kind}-end -->"
    section = "\n".join(
        [
            start,
            f"## {number - 4}. {title}",
            "",
            f"Na stejném holdoutu dosáhl nový kandidát ARI **{metrics['variants'][candidate]['ari']:.6f}**, změna proti dosavadnímu mírnému fine-tuningu **{delta:+.6f}**. Výběr podle tuning: `{metrics['selected_by_tuning']}`. Ostatní datasety a předchozí submission zůstaly stejné.",
            "",
            f"[Samostatný záznam metody {number}](methods/{filename}). Výsledky, ukázky i parametry jsou také ve vykonaném notebooku.",
            end,
        ]
    )
    if start in text:
        text = re.sub(
            re.escape(start) + r"[\s\S]*?" + re.escape(end), lambda _: section, text
        )
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    main.write_text(text, encoding="utf-8")
    report = [
        f"# {title}",
        "",
        *lines[2:],
        "",
        "![Výsledky](variant_comparison.png)",
        "![Příklady shod](retrieval_examples.png)",
        "",
    ]
    if kind == "wildfusion":
        report += [
            "![Kalibrace](calibration_curves.png)",
            "![ALIKED body](feature_examples.png)",
            "",
            "Zdroje: [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/), [ALIKED/LightGlue](https://github.com/cvg/LightGlue).",
            "",
        ]
    else:
        report += [
            "![Průběh](training_curves.png)",
            "![Augmentace](augmentation_examples.png)",
            "",
        ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


def notebook(kind, output):
    import nbformat
    from nbclient import NotebookClient
    from tools.update_lynx_experiments_notebook import update

    prefix = INFO[kind][3]
    path = ROOT / "notebooks/01_megadescriptor_baseline.ipynb"
    original = nbformat.read(path, as_version=4)
    preserved = {
        cell.id: copy.deepcopy(cell)
        for cell in original.cells
        if not cell.id.startswith(prefix)
        and (cell.cell_type != "code" or cell.execution_count is not None)
    }
    backup = (
        path.parent
        / "backups"
        / f"01_before_{kind}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.ipynb"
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
    if any(cell.execution_count is None for cell in code) or any(
        item.get("output_type") == "error" for cell in code for item in cell.outputs
    ):
        raise AssertionError("Notebook has errors or unexecuted code")
    nbformat.validate(value)
    nbformat.write(value, path)
    return {
        "executed_code_cells": len(code),
        "historical_cells_preserved": all(
            cell == preserved[cell.id] for cell in value.cells if cell.id in preserved
        ),
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def finalize(kind, output, metrics):
    verify_protected(metrics["protected_artifacts"])
    figures(kind, output, metrics)
    records(kind, output, metrics)
    verification = notebook(kind, output)
    data, _, _, _, _ = inputs()
    expected = set(data.loc[data.role.eq("holdout"), "image_id"])
    names = (
        ["calibrated_md", "wildfusion"]
        if kind == "wildfusion"
        else ["pretrained", "finetuned"]
    )
    for name in names:
        predictions = pd.read_csv(output / f"{name}_holdout.csv", dtype="string")
        if (
            predictions.image_id.duplicated().any()
            or set(predictions.image_id) != expected
        ):
            raise AssertionError("Holdout coverage differs")
    verify_protected(metrics["protected_artifacts"])
    write_json(
        output / "verification.json",
        {
            "status": "passed",
            **verification,
            "holdout_coverage_verified": True,
            "protected_artifacts_unchanged": True,
        },
    )
    write_json(
        output / "status.json",
        {"stage": "complete", "selected_by_tuning": metrics["selected_by_tuning"]},
    )
    print("LYNX_EXPERIMENT_VERIFIED", kind, json.dumps(verification), flush=True)
