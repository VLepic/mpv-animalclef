"""Create mask examples, retrieval diagnostics and a four-variant report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def make_report(data, data_root, output, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    root = Path(metrics["segmentation"]["root"])
    records = pd.DataFrame(json.loads((root / "records.json").read_text())).set_index("image_id")
    by_id = data.set_index("image_id")
    chosen = []
    for view in ["top", "right", "left", "bottom"]:
        candidates = data[data.role.eq("gallery") & data.orientation.eq(view)]
        if len(candidates):
            chosen.extend(candidates.sample(n=min(2, len(candidates)), random_state=2026).image_id.tolist())
    flags = records[(records.status != "sam_mask") | (records.seed_coverage < .5)].head(2).index.tolist()
    chosen = list(dict.fromkeys(chosen + flags))[:8]
    fig, axes = plt.subplots(len(chosen), 4, figsize=(14, 2.8*len(chosen)), squeeze=False)
    for row_axes, image_id in zip(axes, chosen):
        record, row = records.loc[image_id], by_id.loc[image_id]
        paths = [Path(data_root)/row.path, root/record.mask_path, root/record.rgb_path, root/record.spot_path]
        for ax, path, title in zip(row_axes, paths, [f"Original {image_id} / {row.orientation}", "SAM 3.1 body mask", "RGB on black", "LAB yellow pattern"]):
            with Image.open(path) as image:
                ax.imshow(ImageOps.contain(image.convert("RGB"), (600, 440)))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "mask_examples.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    comparison = pd.read_csv(output / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#587b95", "#368a78", "#c18c37", "#a56b9c"]
    for ax, column, title in zip(axes, ["holdout_ari", "known_top1_accuracy", "known_recall_at5_images"], ["Holdout ARI", "Known-query 1-NN accuracy", "Known-query recall@5 images"]):
        bars = ax.bar(list("ABCD"), comparison[column], color=colors)
        ax.set(title=title, ylim=(min(-.03, float(comparison[column].min())-.03), 1.07))
        ax.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, comparison[column]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.025, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "variant_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist(records.animal_fraction, bins=30, color="#337c91")
    axes[0].set(title="Animal mask coverage", xlabel="Fraction of original pixels")
    axes[1].hist(records.spot_fraction_inside_animal, bins=30, color="#c18c37")
    axes[1].set(title="Extracted yellow pattern", xlabel="Fraction of animal pixels")
    axes[2].hist(records.model_confidence, bins=30, color="#368a78")
    axes[2].set(title="SAM model confidence", xlabel="Model score (not mask IoU)")
    fig.tight_layout()
    fig.savefig(output / "mask_diagnostics.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    predictions = {name: pd.read_csv(output/f"{name}_holdout.csv", dtype={"image_id": "string", "nearest_image_id": "string"}) for name in metrics["variants"]}
    examples = []
    for name in ["C_sam_local", "D_spots_local"]:
        frame = predictions[name]
        for success in [True, False]:
            subset = frame[frame.is_known & frame.top1_correct.eq(success)]
            if len(subset):
                examples.append((name, subset.sort_values("confidence", ascending=False).iloc[0]))
    if examples:
        fig, axes = plt.subplots(len(examples), 3, figsize=(12, 2.8*len(examples)), squeeze=False)
        for row_axes, (name, prediction) in zip(axes, examples):
            query, nearest = records.loc[prediction.image_id], records.loc[prediction.nearest_image_id]
            key = "spot_path" if name.startswith("D_") else "rgb_path"
            paths = [Path(data_root)/by_id.loc[prediction.image_id, "path"], root/query[key], root/nearest[key]]
            labels = [f"{name[0]} query {prediction.image_id}", f"Query: {prediction.identity}", f"Nearest: {prediction.nearest_identity}\nscore={prediction.confidence:.1f}"]
            for ax, path, label in zip(row_axes, paths, labels):
                with Image.open(path) as image:
                    ax.imshow(ImageOps.contain(image.convert("RGB"), (550, 400)))
                ax.set_title(label, fontsize=8, color="#257044" if prediction.top1_correct else "#b13d31")
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / "local_match_examples.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    lines = ["# Mlok: SAM 3.1 a čtyři varianty", "",
        "Všechny varianty používají přesně původní validační rozdělení: 560 referencí, 438 ladicích a 390 holdout obrázků. Holdout obsahuje 113 známých a 277 nových dotazů. Testovacích 689 obrázků má skryté identity a neúčastní se ladění ani měření skóre.", "",
        f"SHA256 původního split manifestu: `{metrics['split_sha256']}`.", "",
        "| Varianta | Holdout ARI | 1-NN známých | Recall@5 známých |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples():
        lines.append(f"| {row.label} | {row.holdout_ari:.4f} | {100*row.known_top1_accuracy:.2f} % | {100*row.known_recall_at5_images:.2f} % |")
    lines += ["", "![Porovnání](variant_comparison.png)", "",
        "Tato tabulka měří pouze mloky na lokální validaci a nelze ji přímo srovnávat s celkovým soutěžním skóre.", "",
        "U všech variant používáme 1-NN; prahy přijetí známé identity a average-link clusteringu jsou vybrány výhradně na ladicí části. Cosine skóre a počty lokálních shod mají jiné jednotky, proto mají vlastní grid prahů. A reprodukuje původní baseline. Opakované experimenty na již používaném holdout jsou průzkumné, nikoli nový nezávislý test.", "",
        "## Masky", "",
        "Používáme detektor z oficiálního checkpointu SAM 3.1 s tri-head backbone, načtený se strict kontrolou všech vah. Video tracker se nealokuje. Prompty jsou `salamander`, případně `salamander head` a `animal`; zbývající případy využijí vizuální rámeček. Výběr masky používá pouze modelovou jistotu a barevné indicie, nikoli identity.",
        "Pozadí vyplníme černě a tělo ořízneme s okrajem 2.5 %. B tak měří společný efekt odstranění pozadí a ořezu. Barevný vzor extrahujeme LAB/Otsu uvnitř masky. RGB a binární vzor mají stejné souřadnice a ořez. Orientaci v této ablation dodatečně nenarovnáváme.", "",
        f"Zpracováno {metrics['segmentation']['completed_images']} snímků; explicitních návratů k původnímu rámci po selhání segmentace: **{metrics['segmentation']['fallbacks']}**. Pravdivé pixelové masky nemáme, takže nelze tvrdit naměřené IoU segmentace. `model_confidence` je odhad modelu.", "",
        "![Ukázky masek](mask_examples.png)", "![Diagnostika masek](mask_diagnostics.png)", "",
        "## Lokální shody", "",
        f"SuperPoint extrahuje maximálně 256 bodů při delší straně obrazu 1024 px. LightGlue používá všech 9 vrstev, vypnuté adaptivní prořezávání a mixed precision. Skóre je počet vzájemných shod s jistotou alespoň 0.65. Pro každou lokální variantu se počítá všech **{metrics['local_pairs_per_variant']:,}** potřebných párů, včetně celé galerie; MegaDescriptor nepředvybírá kandidáty.",
        "Padding bodů se ignoruje v attention i v normalizaci při přiřazování. Implementace se kontroluje proti původnímu LightGlue. Nulový počet shod nepřináší náhodný úspěch při shodných skóre. Shody nemají ručně ověřené bodové korespondence; výsledkem kvality je re-identifikační metrika.", "",
        "![Příklady retrieval](local_match_examples.png)", "",
        "## Omezení a reprodukce", "",
        "42 ze 113 známých holdout dotazů nemá referenci stejného pohledu. Segmentace neobnoví neviditelný povrch; výsledky podle pohledu jsou v `metrics.json`. Při další práci je nutné sledovat také meziroční změny, chybné masky a falešné mosty mezi clustery.",
        "Soutěžní test ani jeho skóre zde neměříme. Pro předtrénované modely nebyl proveden audit překryvu s trénovacími daty autorů.", "",
        "```bash", "cd /workspace", "python tools/run_salamander_ablation.py --batch-size 32", "```", "",
        "Výstupy: `comparison.csv`, `metrics.json`, `selected_parameters.json`, `tuning_trials.csv`, `mask_qc.csv`, holdout predikce jednotlivých variant a cache masek, embeddingů a lokálních shod. Vstupní data se nemění. Nové spuštění pokračuje od uloženého průběhu.", "",
        "SAM běží v odděleném `/config/home/.venvs/sam3`, které sdílí PyTorch z `/opt/venv`, ale má vlastní NumPy 1.26 a OpenCV 4.11. Baseline ponechává původní NumPy 2 a OpenCV 5.", "",
        "Zdroje: [SAM 3](https://github.com/facebookresearch/sam3), [SAM 3.1](https://huggingface.co/facebook/sam3.1), [LightGlue](https://github.com/cvg/LightGlue), [segmentace vzorů mloků](https://arxiv.org/html/2611.01601v1).", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
