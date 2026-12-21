"""Figures and a reproducible report for the lynx/turtle SAM comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def make_report(data, data_root, output, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    dataset = metrics["dataset"]
    root = Path(metrics["segmentation"]["root"])
    records = pd.DataFrame(json.loads((root / "records.json").read_text())).set_index("image_id")
    by_id = data.set_index("image_id")
    chosen = []
    for view, group in data[data.role.eq("gallery")].groupby("orientation", sort=True):
        chosen.append(group.sample(n=1, random_state=2026).image_id.iloc[0])
    flags = records[records.status.ne("sam_mask")].sort_index().head(2).index.tolist()
    chosen = list(dict.fromkeys(chosen[:6] + flags))

    def plot_masks(image_ids, filename):
        fig, axes = plt.subplots(len(image_ids), 3, figsize=(12, 2.7*len(image_ids)), squeeze=False)
        for row_axes, image_id in zip(axes, image_ids):
            record, row = records.loc[image_id], by_id.loc[image_id]
            paths = [Path(data_root)/row.path, root/record.mask_path, root/record.rgb_path]
            titles = [f"Original {image_id} / {row.orientation or 'unspecified'}", f"SAM 3.1: {record.status}\n{record.prompt or 'all prompts failed'}, score={record.model_confidence:.3f}", "RGB cutout on black"]
            for ax, path, title in zip(row_axes, paths, titles):
                with Image.open(path) as image:
                    ax.imshow(ImageOps.contain(image.convert("RGB"), (600, 400)))
                ax.set_title(title, fontsize=8)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=120, bbox_inches="tight")
        plt.close(fig)

    plot_masks(chosen, "mask_examples.png")
    gallery_records = records.loc[data.loc[data.role.eq("gallery"), "image_id"]]
    successful = gallery_records[gallery_records.status.eq("sam_mask")]
    problematic = list(dict.fromkeys(successful.sort_values("animal_fraction").head(2).index.tolist()
        + successful.sort_values("model_confidence").head(2).index.tolist()
        + gallery_records[gallery_records.status.ne("sam_mask")].sort_index().head(2).index.tolist()))
    if problematic:
        plot_masks(problematic, "mask_qc_examples.png")

    comparison = pd.read_csv(output / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title in zip(axes, ["holdout_ari", "known_top1_accuracy", "known_recall_at5_images"], ["Holdout ARI", "Known-query 1-NN accuracy", "Known-query recall@5"]):
        bars = ax.bar(["Original", "SAM fixed", "SAM tuned"], comparison[key], color=["#587b95", "#a28cbb", "#368a78"])
        ax.set(title=title, ylim=(min(-.03, float(comparison[key].min())-.03), 1.07))
        ax.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, comparison[key]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.02, f"{value:.4f}", ha="center", fontsize=9)
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(output / "variant_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(records.animal_fraction, bins=30, color="#337c91")
    axes[0].set(title="Mask area", xlabel="Fraction of original pixels")
    axes[1].hist(records.model_confidence, bins=30, color="#368a78")
    axes[1].set(title="Model confidence (not mask IoU)")
    counts = records.status.value_counts()
    axes[2].bar(["SAM mask", "Full-frame fallback"], [int(counts.get("sam_mask", 0)), int(counts.get("failed_full_frame_fallback", 0))], color=["#368a78", "#b66b57"])
    axes[2].set(title="All images, including hidden test")
    fig.tight_layout()
    fig.savefig(output / "mask_diagnostics.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    lines = [f"# {dataset}: SAM 3.1 na černém pozadí", "",
        "Srovnání používá původní rozdělení galerie / tuning / holdout. Model MegaDescriptor-L-384, jeho revision, BF16 a transformace zůstávají stejné. SAM zároveň odstraňuje pozadí a ořezává snímek s okrajem 2.5 %; nejde o izolovaný test samotné barvy pozadí.", "",
        f"Split SHA256: `{metrics['split_sha256']}`.", "",
        "| Varianta | Holdout ARI | 1-NN známých | Recall@5 známých |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples():
        lines.append(f"| {row.label} | {row.holdout_ari:.6f} | {100*row.known_top1_accuracy:.2f} % | {100*row.known_recall_at5_images:.2f} % |")
    lines += ["", "Původní kontrola numericky reprodukuje dřívější baseline. Varianta s původními prahy zachovává i původní k; druhá varianta SAM znovu ladí k ∈ {1, 3, 5} a oba prahy pouze na původním tuning. Holdout ani skrytý test se k ladění nepoužívá.", "",
        f"Počty snímků podle rolí: `{metrics['split_counts']}`.", "",
        "![Výsledky](variant_comparison.png)", "",
        "## Masky a kontrola", "",
        f"Použit správný SAM 3.1 tri-head detektor se striktním načtením všech vah. Prompty v pořadí: `{metrics['segmentation']['config']['prompts']}`. První úspěšný prompt vybere masku podle modelové jistoty a slabé preference větší plochy. Nepoužívá identity, barvu skvrn ani validační úspěšnost.", "",
        f"Uloženo {metrics['segmentation']['completed_images']} masek pro train i test, z toho **{metrics['segmentation']['fallbacks']}** explicitních návratů k celému původnímu snímku po nenalezení masky. Tyto případy nejsou vyřazeny z metrik. Masky, foreground pixely, přesně černé pozadí a neměnnost zdrojových souborů prošly kontrolou (`mask_integrity.json`). Nemáme anotované masky, takže confidence ani pixelová kontrola nevyjadřují segmentační IoU.", "",
        "Ukázky jsou předem určený vzorek z galerie podle pohledu a příklady selhání; výběr není založen na reidentifikační úspěšnosti. Doplňková QC tabule ukazuje nejmenší masky, nízkou confidence a fallback z galerie. U neúplných či zakrytých těl může vybraná maska ponechat jen jednu viditelnou část; pixelová integrita tento sémantický problém neodhaluje.", "",
        "![Originál, maska, výřez](mask_examples.png)", "![Případy ke kontrole](mask_qc_examples.png)", "![Diagnostika](mask_diagnostics.png)", ""]
    if dataset == "LynxID2025":
        lines += ["U kontrolovaných originálů rysů už je zvíře na černém pozadí přímo v dodaném datasetu. Původní baseline tyto snímky přebírala; sama je nesegmentovala. Tento experiment proto u takových snímků měří opakovanou segmentaci a další ořez.",
            f"Diagnostika původních snímků: medián podílu přesně černých pixelů {100*metrics['mask_integrity']['original_exact_black_fraction_median']:.2f} %; alespoň 10 % přesně černých pixelů má {metrics['mask_integrity']['original_images_with_at_least_10_percent_exact_black']} z {len(data)} snímků. To samo o sobě nenahrazuje ruční anotaci pozadí.", ""]
    lines += ["## Reprodukce a omezení", "", "```bash", f"python tools/run_animal_ablation.py --datasets {dataset}", "```", "",
        "Cache embeddingů zahrnuje původ a hash segmentačních záznamů včetně hashů zdrojových snímků. Data i dosavadní submission soubory zůstávají zachované. Soutěžní test má skryté identity; zde není naměřeno nové Kaggle skóre. Jde o další průzkumný experiment na již používaném holdout, nikoli o nový nezávislý test. Překryv předtrénovacích dat MegaDescriptoru se soutěžními daty nebyl auditován.", "",
        "Zdroje: [SAM 3](https://github.com/facebookresearch/sam3), [SAM 3.1](https://huggingface.co/facebook/sam3.1), [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384).", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
