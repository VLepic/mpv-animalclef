# Stejný mlok v dotazech a mezi referenčními fotografiemi

Opakované dělení středních mločích skupin z pokusu 107 na dvou nových sadách správně rozpojilo **42/42 a 4/4 párů**, když banka obsahovala všechny dostupné označené fotografie mimo vlastní dotazy. Na původním holdoutu správně odstranilo 12/12. Po započtení každé dvojice pouze jednou je to 54/54 v tomto měření. Dvě nové 500snímkové sady doplnily 42 dvojic, které předchozí zkoušky 107 a 109 nezměnily. Celkem bylo u pravidla pro skupiny s 5 až 12 snímky správných **134 ze 134 různých řezů na označených fotkách**. Jedna dřívější sestava v pokusu 109 zůstala bez zásahu. `removed_pairs.csv` · `decision.csv` · [Dřívější zátěžová zkouška](../109_salamander_density_transfer/README.md)

| Sada | Pouze cizí zvířata | Smíšená banka téže velikosti a skladby pohledů | Všechny volné fotografie | Změna ARI v posledním režimu |
|---|---:|---:|---:|---:|
| První panel, 500 fotek | 31/31 | 37/37 | 42/42 | +0,01590 |
| Druhý panel, dalších 500 fotek a jiné identity | 0/0 | 4/4 | 4/4 | +0,00115 |
| Původní holdout, 384 fotek a celý výchozí postup | 12/12 | 12/12 | 12/12 | +0,00833 |

Tabulka uvádí počet správně odstraněných chybných párů vůči všem odstraněným párům. V celé rozšiřující bance mělo alespoň jednu další fotografii stejného jedince 350/500, 151/500 a 111/384 dotazů. Větší počet nalezených chybných vazeb na prvním panelu se objevil už při stejně velké smíšené bance. Skutečné identity dotazů se při shlukování nepoužívají. Ve druhém panelu byly dvě z nově rozpojených dvojic mezi dvěma zvířaty bez reference stejné identity a další dvě překročily hranici podmnožin. U jedinců mimo galerii použitou k trénování MiewID činil přírůstek ARI +0,01288, 0 a +0,00272. `coverage.csv` · `evaluation.csv` · `references.csv.gz`

V soutěžním `../107_salamander_density_repeats/mloci_deleni_potvrzene_opakovanym_shlukovanim.csv` se oddělují tři fotografie a zaniká 16 vazeb. Varianta je ve frontě na 13. prosince od 09:00 UTC, po výsledcích želv a rysů. Pravidlo pro skupiny 2–4 z pokusu 108 by odstranilo šest dalších soutěžních vztahů. Ve smíšené bance na druhém 500snímkovém panelu správně odstranilo 12 ze 13 párů, na podmnožině mimo galerii MiewID ale přerušilo jediný správný pár a ARI kleslo o 0,00276. Pro toto okno jsme vybrali samotné dělení středních skupin. `../107_salamander_density_repeats/odevzdani/window.json` · `../107_salamander_density_repeats/odevzdani/offline_checks.csv`

Nové panely po 500 fotkách obsahují každý 284 hřbetních pohledů. První panel zahrnuje 193 označených jedinců a druhý 308. Rozdělení identit pro učení a kalibraci předchozího kroku 63 je oddělené od příslušného panelu. Obě nové sady jsou vzájemně disjunktní, původní holdout se s první může překrývat. Při výpočtu původního holdoutu reprodukovala banka bez shodných identit původní dělení podle 107 i 108. [Předem zapsaný postup](protokol.md) · [Implementace](../salamander_reference_overlap.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_reference_overlap
```
