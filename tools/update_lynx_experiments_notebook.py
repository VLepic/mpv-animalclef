"""Independent notebook sections for methods 15 and 16."""

import json
from pathlib import Path

PREFIXES = ("lynx-wildfusion-", "lynx-strongaug-")


def update(path=None):
    path = (
        Path(path)
        if path
        else Path(__file__).resolve().parents[1]
        / "notebooks/01_megadescriptor_baseline.ipynb"
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    old = {cell.get("id"): cell for cell in notebook["cells"]}
    notebook["cells"] = [
        cell
        for cell in notebook["cells"]
        if not cell.get("id", "").startswith(PREFIXES)
    ]
    extra = []

    def add(prefix, kind, text):
        index = sum(cell["id"].startswith(prefix) for cell in extra)
        cell = {
            "cell_type": kind,
            "id": prefix + f"{index:02d}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        previous = old.get(cell["id"])
        if (
            previous
            and kind == "code"
            and "".join(previous["source"]) == "".join(cell["source"])
        ):
            for key in ["execution_count", "outputs", "metadata"]:
                cell[key] = previous[key]
        extra.append(cell)

    p = PREFIXES[0]
    add(
        p,
        "markdown",
        """# 15 – Rysi: WildFusion, MegaDescriptor + ALIKED/LightGlue

Používáme původní galerii 1256 / tuning 643 / holdout 1058. Globální embeddingy pocházejí z **validačního** fine-tuned MD, trénovaného jen na galerii. Finální model na 77 identitách se zde nepoužívá.

Oficiální WildFusion průměruje kalibrované globální a lokální skóre. Kalibrace i prahy se fitují pouze na tuning. ALIKED má max. 512 bodů, delší stranu 512 px; LightGlue počítá shody od confidence 0.65. Lokální porovnání má rozpočet top 100 kandidátů pro query–gallery i query–query. Ostatní lokální skóre explicitně znamenají 0 shod; nejde o exhaustivní porovnání.
""",
    )
    add(
        p,
        "code",
        """import hashlib

fusion_output = Path('/workspace/outputs/lynx_wildfusion')
fusion_metrics = json.loads((fusion_output / 'metrics.json').read_text()) if (fusion_output / 'metrics.json').exists() else None
if fusion_metrics is None:
    print('WildFusion čeká nebo běží:', json.loads((fusion_output / 'status.json').read_text()) if (fusion_output / 'status.json').exists() else 'čeká')
else:
    assert hashlib.sha256((output / 'split_manifest.csv').read_bytes()).hexdigest() == fusion_metrics['split_sha256']
    display(pd.read_csv(fusion_output / 'comparison.csv'))
    display(Image(filename=str(fusion_output / 'variant_comparison.png')))
""",
    )
    add(
        p,
        "markdown",
        """## Kalibrace, body a pokrytí kandidátů

Kontrola kalibrovaného MD odděluje vliv kalibrace od přidaných lokálních shod. Křivky se neučí z holdoutu. Pokrytí kandidátů na holdoutu je pouze následná diagnostika, podle které se rozpočet nemění.
""",
    )
    add(
        p,
        "code",
        """if fusion_metrics is not None:
    display(Image(filename=str(fusion_output / 'calibration_curves.png')))
    display(Image(filename=str(fusion_output / 'feature_examples.png')))
    display(fusion_metrics['candidate_coverage'])
    display(fusion_metrics['matching']['upstream_checks'])
""",
    )
    add(
        p,
        "markdown",
        """## Změny nejbližších shod

Ukázky zahrnují zlepšené i zhoršené 1-NN shody; finální k se volí zvlášť na tuning. Všechny metriky níže patří stejnému lokálnímu holdoutu, nikoli Kaggle testu.
""",
    )
    add(
        p,
        "code",
        """if fusion_metrics is not None:
    display(Image(filename=str(fusion_output / 'retrieval_examples.png')))
    display(pd.DataFrame({name: value['parameters'] for name, value in fusion_metrics['variants'].items()}).T)
    print('Varianta vybraná podle tuning:', fusion_metrics['selected_by_tuning'])
""",
    )
    add(
        p,
        "markdown",
        """[Samostatný záznam metody 15](../docs/methods/15_rysi_wildfusion.md) · [Report](../outputs/lynx_wildfusion/report.md). Ostatní datasety a předchozí modely zůstávají zachované.
""",
    )
    p = PREFIXES[1]
    add(
        p,
        "markdown",
        """# 16 – Rysi: fine-tuning se silnějšími augmentacemi

Proti metodě 14 měníme pouze augmentace. Stejný původní předtrénovaný model, seed, galerie, trénované bloky, ArcFace, learning rate, sampler, limit epoch i patience. Nepokračujeme z již dotrénovaného modelu.

Silnější politika: rotace ±10°, posun 4 %, scale 0.9–1.1; jas/kontrast 25 %, sytost 15 %, grayscale 20 %; blur s pravděpodobností 20 %, JPEG s 25 % (kvalita 55–95), zakrytí s 20 % (1–8 % plochy). Bez horizontálního převracení. Tuning i holdout zůstávají bez augmentací.
""",
    )
    add(
        p,
        "code",
        """aug_output = Path('/workspace/outputs/lynx_strong_augmentation')
aug_metrics = json.loads((aug_output / 'metrics.json').read_text()) if (aug_output / 'metrics.json').exists() else None
if aug_metrics is None:
    print('Silnější augmentace čekají nebo běží:', json.loads((aug_output / 'status.json').read_text()) if (aug_output / 'status.json').exists() else 'čeká')
else:
    assert hashlib.sha256((output / 'split_manifest.csv').read_bytes()).hexdigest() == aug_metrics['split_sha256']
    display(pd.read_csv(aug_output / 'comparison.csv'))
    display(Image(filename=str(aug_output / 'variant_comparison.png')))
    display(Image(filename=str(aug_output / 'training_curves.png')))
""",
    )
    add(
        p,
        "markdown",
        """## Ukázky mírných a silnějších augmentací

Ukázky jsou pouze z galerie. Varianty vznikají znovu při každém trénovacím načtení; nezvyšují počet skutečných identit. Černé zakrytí se aplikuje před normalizací, aby odpovídalo černým pixelům ve vstupu.
""",
    )
    add(
        p,
        "code",
        """if (aug_output / 'augmentation_examples.png').exists():
    display(Image(filename=str(aug_output / 'augmentation_examples.png')))
if aug_metrics is not None:
    display(pd.read_csv(aug_output / 'history.csv'))
    display(json.loads((aug_output / 'smoke_check.json').read_text()))
""",
    )
    add(
        p,
        "markdown",
        """## Holdout po výběru epochy

Epochu vybírá pouze tuning ARI. Holdout se používá až pro závěrečné srovnání. Jedna seed a opakovaně používaný holdout znamenají průzkumný výsledek. Mloci zachovávají žlutý vzor + SuperPoint/LightGlue, želvy původní MegaDescriptor a ještěři původní fallback.
""",
    )
    add(
        p,
        "code",
        """if aug_metrics is not None:
    display(Image(filename=str(aug_output / 'retrieval_examples.png')))
    print('Vybraná trénovaná epocha:', aug_metrics['best_epoch'])
    print('Volba podle tuning:', aug_metrics['selected_by_tuning'])
""",
    )
    add(
        p,
        "markdown",
        """[Samostatný záznam metody 16](../docs/methods/16_rysi_silnejsi_augmentace.md) · [Report](../outputs/lynx_strong_augmentation/report.md).

Oba experimenty lze spustit nezávisle na SSH pomocí `python tools/run_lynx_experiments.py --detach`. Dosavadní submission soubory zůstávají zachované.
""",
    )
    notebook["cells"].extend(extra)
    path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    update()
