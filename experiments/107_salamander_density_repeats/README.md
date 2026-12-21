# Opakované ověření rozdělení čtyř mločích skupin

**Výsledek na Kaggle** · Veřejné ARI 0.61171 · [Odevzdání 59720272](odevzdani/kaggle_result.json)

Odevzdání **59720272** získalo 11. prosince veřejné skóre **0,61171**. Rozdělení mločích skupin přidalo k potvrzené želví variantě 59720218 **0,00028** bodu z jejího skóre 0,61143. `odevzdani/zelvy_podle_data_a_mloci_podle_opakovaneho_shlukovani.csv` · [Potvrzení Kaggle](odevzdani/kaggle_result.json) · `odevzdani/plan.json` · [Výsledek výchozího odevzdání](../75_turtle_unseen_seasons/kaggle_result.json)

Tři ze čtyř soutěžních skupin navržených v pokusu 105 se rozdělily při všech pěti výběrech referenčních fotek. Jednohlasná varianta odděluje tři jednotlivé snímky a ruší **16 původních společných přiřazení**. Ve čtvrté skupině navrhly oddělení pouze tři běhy z pěti. Samostatná mločí varianta vycházela z odevzdání 59704689. Na původních označených sadách bylo správných **78 ze 78 různých řezů** po započtení každé dvojice pouze jednou. `mloci_deleni_potvrzene_opakovanym_shlukovanim.csv` · `votes.csv` · `manifest.json`

Dvě další sady s možným překryvem jedinců mezi dotazy a referencemi doplnily 42 různých správných řezů a ARI se na obou zvýšilo. Celkový počet správných řezů napříč původními panely a kontrolami 109 a 110 je 134 ze 134 po započtení každého páru jednou. [Měření s překryvem](../110_salamander_reference_overlap/README.md)

| Hodnocení | Správně odstraněné / odstraněné páry | Změna ARI |
|---|---:|---:|
| První polovina, 694 fotek | 12/12 | +0,00293 |
| Druhá polovina, jiné identity, 694 fotek | 37/37 | +0,00862 |
| Původní holdout, 384 fotek | 12/12 | +0,00833 |
| Jeho podmnožina mimo galerii MiewID, 273 fotek | 3/3 | +0,00272 |
| Panel s novým shlukováním, 718 fotek | 5/5 | +0,00104 |
| Samostatně shlukovaní jedinci mimo galerii, 589 fotek | 12/12 | +0,00317 |

Při jednotlivých výběrech se na soutěžních mlocích měnilo 20, 31, 34, 36 nebo 21 párových vztahů. Celkem 24 dalších soutěžních párů se rozdělilo v některém z opakování a každý z nich získal nejvýše čtyři hlasy. Pravidlo dovoluje pouze původně navržené řezy. Požadavek alespoň čtyř hlasů vede na soutěži ke stejným 16 změnám jako jednomyslnost, ale na druhé označené polovině by navíc přerušil i jednu správnou vazbu. Každý běh používá dvě sady po 300 snímcích a plnou banku. Náhodné výběry se překrývají, stejně jako některé hodnoticí panely. `evaluation.csv` · `draws.csv.gz` · [Předem zapsaný protokol](protokol.md)

Při prvním sestavení tabulky výsledků zachytila kontrola reprodukce, že pandas neuplatnil úpravy přiřazení prováděné přes dočasný sloupec. Každé přiřazení se nyní ukládá do samostatné řady. Po opakovaném vyhodnocení všech šest původních sad souhlasilo ve všech párových vztazích s 105. Výpočet nových sousedství proběhl jednou. [Výpočet](../salamander_density_repeats.py) · [Srovnání na dalších dvou panelech](../109_salamander_density_transfer/README.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_density_repeats
```
