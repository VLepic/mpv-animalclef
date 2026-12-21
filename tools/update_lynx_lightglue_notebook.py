"""Append method-18 LightGlue training and same-validation comparison."""

import json
from pathlib import Path

PREFIX = "lynx-lightglue-ft-"


def update(path=None):
    path = (
        Path(path)
        if path
        else Path(__file__).resolve().parents[1]
        / "notebooks/01_megadescriptor_baseline.ipynb"
    )
    nb = json.loads(path.read_text(encoding="utf-8"))
    old = {c.get("id"): c for c in nb["cells"]}
    nb["cells"] = [c for c in nb["cells"] if not c.get("id", "").startswith(PREFIX)]
    texts = [
        (
            "markdown",
            """# 18 – Rysi: dotrénování LightGlue se zamraženým ALIKED

Stejná galerie 1256 / tuning 643 / holdout 1058. ALIKED a validační MegaDescriptor jsou pevné. Poslední tři bloky LightGlue a finální přiřazovací vrstva se učí pouze ze syntetických geometrických dvojic galerie. Kalibraci, checkpoint, k a prahy vybírá pouze tuning.

Porovnání doplňuje původní LightGlue ve FP32. Tato kontrola odděluje změnu vah od změny numerické přesnosti; původní reference používá AMP. Kontrolní varianta má vlastní kalibraci a prahy vybrané výhradně na stejném tuning.
""",
        ),
        (
            "code",
            """from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

lg_output = Path('/workspace/outputs/lynx_lightglue_finetune')
lg_metrics = json.loads((lg_output/'metrics.json').read_text()) if (lg_output/'metrics.json').exists() else None
if lg_metrics is None:
    print(json.loads((lg_output/'status.json').read_text()) if (lg_output/'status.json').exists() else 'Čeká na spuštění')
else:
    display(pd.read_csv(lg_output/'comparison.csv'))
    display(Image(filename=str(lg_output/'comparison.png')))
""",
        ),
        (
            "markdown",
            """## Průběh a volba checkpointu

NLL se učí pravdivé bodové shody podle známé homografie. Maximum 6 epoch, patience 2, LR 1e-5, accumulation 4. Nejlepší dotrénovanou epochu vybírá tuning ARI; vedle ní je samostatná původní reference WildFusion. Holdout se vyhodnotí až po uzavření výběru.
""",
        ),
        (
            "code",
            """if lg_metrics is not None:
    display(pd.read_csv(lg_output/'history.csv'))
    display(Image(filename=str(lg_output/'training_curves.png')))
    display(json.loads((lg_output/'smoke_check.json').read_text()))
    print('Nejlepší dotrénovaná epocha:', lg_metrics['best_epoch'])
    print('Výběr podle tuning:', lg_metrics['selected_by_tuning'])
""",
        ),
        (
            "markdown",
            """## Příklady trénovacích dvojic a skutečných geometrických shod

Oba pohledy pocházejí ze stejného obrázku původní galerie. Zelené spojnice ukazují odpovídající body podle známé transformace; nejde o odhad současného matcheru. Body na černém pozadí a umělé hraně masky se v loss ignorují.
""",
        ),
        (
            "code",
            """if lg_metrics is not None:
    display(Image(filename=str(lg_output/'synthetic_examples.png')))
    print('ALIKED beze změny:', lg_metrics['aliked_frozen_unchanged'])
    print('Zamražená část LightGlue beze změny:', lg_metrics['frozen_matcher_parameters_unchanged'])
    print('Počty párů pro tuning a holdout:', lg_metrics['tuning_pairs'], lg_metrics['holdout_pairs'])
""",
        ),
        (
            "markdown",
            """## Změny identifikace na stejném holdoutu

Ukázky obsahují zlepšení, zhoršení a nezměněné 1-NN shody, pokud se vyskytují. Hlavní metrika zůstává ARI celého holdoutu. Ostatní datasety a submission se skóre 0.36236 jsou zachované. Skóre 0.36236 patří dosavadnímu celému CSV, nikoli tomuto novému checkpointu.

[Samostatný záznam metody 18](../docs/methods/18_rysi_lightglue_finetune.md) · [Report](../outputs/lynx_lightglue_finetune/report.md).
""",
        ),
        (
            "code",
            """if lg_metrics is not None:
    display(Image(filename=str(lg_output/'retrieval_examples.png')))
    display(pd.DataFrame({name: value['parameters'] for name,value in lg_metrics['variants'].items()}).T)
    print('Nové Kaggle skóre kandidáta:', lg_metrics['kaggle_score_for_this_candidate'])
""",
        ),
    ]
    for i, (kind, source) in enumerate(texts):
        cell = {
            "id": PREFIX + f"{i:02d}",
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            previous = old.get(cell["id"])
            if previous and "".join(previous["source"]) == source:
                for key in ["execution_count", "outputs", "metadata"]:
                    cell[key] = previous[key]
        nb["cells"].append(cell)
    path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    update()
