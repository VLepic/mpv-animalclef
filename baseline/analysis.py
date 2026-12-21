"""Saved scientific figures and an inspectable Czech Markdown report."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .features import write_json


def analyze_embeddings(metadata, embeddings, splits, holdout, metrics, data_root, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    rng = np.random.default_rng(2026)
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
    pca = PCA(n_components=50, svd_solver="randomized", random_state=2026)
    reduced = pca.fit_transform(np.asarray(embeddings))
    projection = metadata[["image_id", "dataset", "split", "identity"]].copy()
    projection["pc1"], projection["pc2"] = reduced[:, 0], reduced[:, 1]
    projection.to_csv(output / "embedding_projection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.get_cmap("tab10")
    for index, (dataset, group) in enumerate(metadata.groupby("dataset", sort=True)):
        xy = reduced[group.index]
        axes[0].scatter(xy[:, 0], xy[:, 1], s=5, alpha=.4, color=colors(index), label=dataset, rasterized=True)
    for name, marker, color in [("train", ".", "#246fa8"), ("test", "x", "#d66b2e")]:
        xy = reduced[metadata.split.eq(name)]
        axes[1].scatter(xy[:, 0], xy[:, 1], s=7, alpha=.4, marker=marker, label=name, color=color, rasterized=True)
    for ax, title in zip(axes, ["MegaDescriptor: datasets", "MegaDescriptor: train / test"]):
        ax.set(xlabel="PC1", ylabel="PC2", title=title)
        ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "embedding_pca.png", bbox_inches="tight")
    plt.close(fig)

    summaries, pair_rows = {}, []
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (dataset, group) in zip(axes.flat, metadata.groupby("dataset", sort=True)):
        labelled = group[group.split.eq("train") & group.identity.ne("")]
        pairs_same, pairs_different = [], []
        if not labelled.empty:
            identities = [g.index.to_numpy() for _, g in labelled.groupby("identity")]
            multiple = [x for x in identities if len(x) >= 2]
            for _ in range(2500):
                if multiple:
                    members = multiple[int(rng.integers(len(multiple)))]
                    a, b = rng.choice(members, 2, replace=False)
                    pairs_same.append(float(embeddings[a] @ embeddings[b]))
                if len(identities) >= 2:
                    a, b = rng.choice(len(identities), 2, replace=False)
                    i, j = rng.choice(identities[a]), rng.choice(identities[b])
                    pairs_different.append(float(embeddings[i] @ embeddings[j]))
            ax.hist(pairs_same, bins=40, alpha=.55, density=True, label="same identity", color="#287c69")
            ax.hist(pairs_different, bins=40, alpha=.55, density=True, label="different identity", color="#d77548")
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "No labelled train identities", ha="center", transform=ax.transAxes)
        ax.set(title=dataset, xlabel="Cosine similarity", ylabel="Density")
        norms = np.linalg.norm(embeddings[group.index], axis=1)
        summary = {
            "rows": len(group), "embedding_dimensions": embeddings.shape[1],
            "norm_min": float(norms.min()), "norm_max": float(norms.max()),
            "labelled_train_identities": int(labelled.identity.nunique()),
            "same_identity_cosine_mean": float(np.mean(pairs_same)) if pairs_same else None,
            "different_identity_cosine_mean": float(np.mean(pairs_different)) if pairs_different else None,
        }
        repeated = labelled[labelled.identity.map(labelled.identity.value_counts()) >= 2]
        if len(repeated) >= 3 and repeated.identity.nunique() >= 2:
            chosen = rng.choice(repeated.index, size=min(1200, len(repeated)), replace=False)
            labels = metadata.loc[chosen, "identity"]
            if 1 < labels.nunique() < len(labels):
                summary["identity_silhouette_cosine_sample"] = float(silhouette_score(np.asarray(embeddings[chosen]), labels, metric="cosine"))
        summaries[dataset] = summary
        for kind, values in [("same_identity", pairs_same), ("different_identity", pairs_different)]:
            pair_rows.extend({"dataset": dataset, "pair_type": kind, "cosine": x} for x in values)
    fig.tight_layout()
    fig.savefig(output / "similarity_distributions.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(pair_rows).to_csv(output / "similarity_pairs.csv", index=False)

    # Per-dataset PCA of the most frequent labelled identities. Fit per panel so
    # small identity differences are not hidden by between-species variance.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (dataset, group) in zip(axes, metadata[metadata.split.eq("train")].groupby("dataset", sort=True)):
        ids = group.identity.value_counts().head(8).index
        subset = group[group.identity.isin(ids)]
        xy = PCA(n_components=2, random_state=2026).fit_transform(np.asarray(embeddings[subset.index]))
        for i, identity in enumerate(ids):
            mask = subset.identity.eq(identity).to_numpy()
            ax.scatter(xy[mask, 0], xy[mask, 1], s=8, alpha=.6, color=colors(i), label=str(identity).replace(dataset+"_", ""), rasterized=True)
        ax.set(title=dataset, xlabel="local PC1", ylabel="local PC2")
        ax.legend(fontsize=6, markerscale=2)
    fig.tight_layout()
    fig.savefig(output / "identity_pca.png", bbox_inches="tight")
    plt.close(fig)

    # A visual check of one successful and one failed known-ID retrieval per dataset.
    by_id = metadata.set_index("image_id", drop=False)
    rows = []
    for dataset, group in holdout.groupby("dataset", sort=True):
        gallery_ids = set(splits.loc[splits.role.eq("gallery") & splits.dataset.eq(dataset), "identity"])
        known = group[group.identity.isin(gallery_ids)]
        if known.empty:
            continue
        actual_nearest = known.nearest_image_id.map(by_id.identity)
        for correct in [True, False]:
            subset = known[actual_nearest.eq(known.identity).eq(correct)]
            if len(subset):
                rows.append((subset.sort_values("nearest_similarity", ascending=not correct).iloc[0], correct))
    if rows:
        fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3 * len(rows)), squeeze=False)
        for axis_pair, (query, correct) in zip(axes, rows):
            nearest = by_id.loc[query.nearest_image_id]
            for ax, row, heading in zip(axis_pair, [query, nearest], ["Query", "Nearest gallery image"]):
                with Image.open(data_root / row.path) as image:
                    ax.imshow(ImageOps.contain(image.convert("RGB"), (520, 360)))
                ax.set_title(f"{heading}: {row.image_id}\n{row.identity}", fontsize=8, color="#21734d" if correct else "#b84a31")
                ax.axis("off")
            axis_pair[1].set_xlabel(f"cosine={query.nearest_similarity:.4f}")
        fig.suptitle("Holdout retrieval: correct and incorrect 1-NN matches", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .98))
        fig.savefig(output / "nearest_neighbors.png", bbox_inches="tight")
        plt.close(fig)

    per_dataset = metrics["holdout"]["per_dataset"]
    labels = list(per_dataset)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(labels, [per_dataset[d]["ari"] for d in labels], color="#337da1")
    axes[0].set(title="Open-set holdout ARI", ylabel="ARI", ylim=(-.05, 1.05))
    axes[1].bar(labels, [per_dataset[d].get("known_top1_accuracy", 0) for d in labels], color="#2e886d")
    axes[1].set(title="Known-query 1-NN accuracy", ylabel="Accuracy", ylim=(0, 1.05))
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "holdout_metrics.png", bbox_inches="tight")
    plt.close(fig)
    result = {
        "per_dataset": summaries,
        "global_pca_explained_variance_first2": float(pca.explained_variance_ratio_[:2].sum()),
        "global_pca_explained_variance_first50": float(pca.explained_variance_ratio_.sum()),
        "note": "PCA is a projection for inspection, not a measurement of identification accuracy. Pair similarities and silhouettes use labelled training images.",
    }
    write_json(output / "embedding_analysis.json", result)
    return result


def write_report(metrics, output):
    holdout = metrics["holdout"]
    lines = [
        "# MegaDescriptor + kNN: první baseline", "",
        f"Model: `{metrics['model']['config']['model_id']}`; revision `{metrics['model']['config']['revision']}`.",
        "Embedding: 1536 rozměrů, L2 normalizace; celý obrázek 384×384, normalizace mean/std 0.5 podle model card. Bez fine-tuningu.", "",
        "## Vyhodnocení", "",
        "Soutěžní test má skryté identity. Z těchto souborů nelze získat jeho skutečné ARI. `sample_submission.csv` poskytuje formát a pořadí ID, nikoli pravdivé identity.",
        "Přiložené skóre je lokální holdout z označené trénovací části. 20 % identit slouží jako nové identity pouze pro ladění, dalších 20 % pouze pro holdout. Zbytek dodává galerii a známé dotazy. U známých identit držíme datum setkání a přesně stejné embeddingy v jednom splitu; chybějící data nahrazuje pevně seedované rozdělení. Parametry byly vybrány pouze na tuning a teprve potom vyhodnoceny na holdout.", "",
        f"Globální holdout ARI: **{holdout['global_ari']:.4f}**. Průměr ARI přes označené datasety: **{holdout['macro_dataset_ari']:.4f}**.", "",
        "| Dataset | Dotazy známé / nové | ARI | 1-NN accuracy známých | Recall@5 obrázků |", "|---|---:|---:|---:|---:|",
    ]
    for name, data in holdout["per_dataset"].items():
        lines.append(f"| {name} | {data['known_queries']} / {data['unknown_queries']} | {data['ari']:.4f} | {data.get('known_top1_accuracy', 0):.4f} | {data.get('known_recall_at5_images', 0):.4f} |")
    lines += [
        "", "![Holdout metriky](holdout_metrics.png)", "",
        "ARI hodnotí seskupení dotazů; názvy clusterů jsou libovolné. Může proto preferovat čistý clustering i před přiřazováním známých identit do galerie. Accuracy 1-NN známých dotazů je samostatné měření identifikace.", "",
        "## Postup", "",
        "Každý dataset má vlastní galerii. Porovnáváme cosine 1/3/5-NN; pro k > 1 používáme vážené hlasování. Při nedostatečné podobnosti dotaz odmítneme jako nový a odmítnuté obrázky shlukujeme average-link clusteringem. Počty shluků ani identity soutěžního testu nevyužíváme při ladění. Prahy a k jsou v `parameters.json`; celé ladění v `tuning_trials.csv`.",
        "TexasHornedLizards nemá označené trénovací příklady. Používá medián prahů ostatních datasetů; jeho lokální úspěšnost nelze změřit. Tento přenos prahů je slabé místo baseline.", "",
        "## Embeddingy", "",
        "![PCA embeddingů](embedding_pca.png)", "![PCA identit](identity_pca.png)",
        "![Podobnosti stejných a různých identit](similarity_distributions.png)",
        "![Příklady nejbližších sousedů](nearest_neighbors.png)", "",
        f"První dvě globální PCA komponenty zachycují pouze {100*metrics['embedding_analysis']['global_pca_explained_variance_first2']:.2f} % rozptylu; prvních 50 komponent {100*metrics['embedding_analysis']['global_pca_explained_variance_first50']:.2f} %.", "",
        "PCA zobrazuje pouze projekci části informace. Histogramy používají vzorkované páry uvnitř datasetu; pozitivní páry jsou vyvážené přes identity. Podrobné hodnoty jsou v `embedding_analysis.json`.", "",
        "| Dataset | Průměr cosine stejného jedince | Průměr cosine různých jedinců |", "|---|---:|---:|",
    ]
    for name, data in metrics["embedding_analysis"]["per_dataset"].items():
        same, different = data["same_identity_cosine_mean"], data["different_identity_cosine_mean"]
        if same is not None and different is not None:
            lines.append(f"| {name} | {same:.4f} | {different:.4f} |")
    lines += ["", "## Diagnostika tohoto běhu", ""]
    for name, data in holdout["per_dataset"].items():
        accuracy = data.get("known_top1_accuracy")
        if accuracy is not None and accuracy < .1:
            lines.append(f"- {name}: 1-NN identifikace známých dotazů dosahuje pouze {100*accuracy:.2f} %. Tyto embeddingy pro zdejší identifikaci zatím nestačí. Výřezy, orientace, jiné modely a fine-tuning jsou další experimenty; jejich přínos jsme tímto během neměřili.")
    for name, parameters in metrics["parameters"]["per_dataset"].items():
        if parameters["known_min_cosine"] > 1:
            lines.append(f"- {name}: ladění ARI vybralo odmítnutí všech známých shod a samostatné shlukování dotazů. Výstup stále splňuje clusteringový CSV kontrakt; retrieval accuracy výše měří samostatnou 1-NN baseline.")
        if parameters["cluster_min_cosine"] == .35:
            lines.append(f"- {name}: vybraný práh clusteringu je na spodním okraji zkoušeného rozsahu 0.35–0.95. Rozšíření gridu je možný navazující experiment, nikoli již ověřené zlepšení.")
    lines += [
        "", "## Omezení", "",
        "- MegaDescriptor byl předtrénován na veřejných wildlife datech. Doprovodná metadata zahrnují SeaTurtleIDHeads; přesný překryv s obrázky této soutěže jsme neauditovali. Lokální skóre není důkaz generalizace na data, která model při předtrénování neviděl.",
        "- Datum chybí u rysů a část identit má jediné setkání nebo jediný snímek. Pro obrazově podobné série mohou zbývat optimistické efekty; přesné duplicity embeddingů mezi známými query a galerií držíme pohromadě.",
        "- Jde o jednu pevnou lokální validaci a baseline bez doladění modelu. Rozdílné počty snímků ovlivňují globální ARI; uvádíme i výsledky po datasetech.", "",
        "## Výstupy a opakování", "",
        f"- `submission.csv`: všech {metrics['competition_test']['rows']} testovacích ID v původním pořadí se správnými prefixy. Soubor nebyl odeslán na Kaggle.",
        "- `test_predictions.csv`, `holdout_predictions.csv`: přiřazení, podobnosti a nejbližší referenční snímky.",
        "- `split_manifest.csv`, `parameters.json`, `metrics.json`, `knn_comparison.csv`: reprodukovatelné rozdělení, nastavení a metriky.",
        "- `cache/`: embeddingy a přesný popis modelu/preprocessingu. Při změně obrázků se stejnými cestami vymaž příslušnou cache; obsah souborů není součástí jejího klíče.", "",
        "```bash", "cd /workspace", "python tools/run_baseline.py run --data-root /data/animal-clef-26-zcu-fav",
        "python tools/run_baseline.py score --predictions outputs/baseline/submission.csv --ground-truth /workspace/test_ground_truth.csv",
        "```", "",
        "Ground truth musí mít `image_id,identity` (nebo `image_id,cluster`) a přesně všechna testovací ID bez prázdných identit. Scorer ověří pokrytí i prefixy a spočítá ARI globálně i po datasetech.", "",
        "Zdroje: [WildlifeDatasets](https://github.com/WildlifeDatasets/wildlife-datasets), [model card](https://huggingface.co/BVRA/MegaDescriptor-L-384), [oficiální baseline inference](https://wildlifedatasets.github.io/wildlife-tools/megadescriptor/).", "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
