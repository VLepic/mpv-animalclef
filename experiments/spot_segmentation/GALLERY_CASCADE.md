# Globální embedding, výřez a jednotlivé skvrny v trénovací galerii

Navazující pokus trénuje popis skvrn a motivů kontrastivní ztrátou. [Výsledky učeného embeddingu](LEARNED_SPOTS.md)

Článek HSU Lab v mločí fázi C vybírá stejně orientované sousedy z MiewID shortlistu a ověřuje je počtem shod SIFT + LightGlue. Fáze E používá MiewID na celém snímku, těle a výřezu hlavy nebo hlavní žluté skvrny. Na těle a hlavě počítá inliery SIFT po geometrickém ověření. Pro shora–shora článek v tabulce 13 uvádí jiný zdroj globálního skóre a jiný práh počtu inlierů než pro zprava–zprava. V obou fázích jde o spojování soutěžních shluků. Zde zkoušíme přiřazení jednotlivé fotky ke známé identitě, výřezy s několika skvrnami a nakonec párování obrysů skvrn uvnitř zarovnaného výřezu. [Chen, Shen a Hsu, §3.3 a §3.5](https://ceur-ws.org/Vol-4283/paper327.pdf) · [Kód fáze C](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_c_cluster_pair_verification.py#L255)

## Měření

Použili jsme 560 galerijních referencí, 438 ladicích dotazů a 390 holdout dotazů. MiewID z původní HSU pipeline vybírá 20 nejbližších galerijních snímků stejného pohledu. Reranker zkouší výřezy se 3–5 skvrnami z archivovaných masek LAB/Otsu. U pěti finalistů srovnává polohu jednotlivých skvrn uvnitř zarovnaných výřezů a pak jejich obrysy. První hodnocení hledá identitu pro jednotlivé dotazy. Správnost rozhodnutí o neznámém jedinci posuzujeme zvlášť. [Implementace](gallery_cascade.py) · [Párový pilot výřezů](PATCH_RESULTS.md)

Pro srovnání globálního skóre, výřezů a skvrn používáme po pohledech škálu určenou mediánem a 99. percentilem ladicích záporných dvojic. U každé kombinace vybíráme váhu lokálního skóre z hodnot 0, 0,25, 0,50, 0,75 a 1 podle rank‑1 na ladění. Porovnáváme stejnou váhu pro oba pohledy a samostatné váhy. Prahy odmítnutí se kalibrují po pohledech na nejvýše 5 % falešných přijetí nových ladicích jedinců. Prahy a váhy se do holdoutu přenesly beze změny.

## Výsledky

Z 390 holdout fotek má 71 v galerii správnou referenci ze stejného pohledu a 42 jen z jiného pohledu. Zbylých 277 patří novým jedincům. Top 20 MiewID stejného pohledu obsahuje pravou identitu u 43 ze 71 dotazů, top 50 u 53 a top 80 u 55. Plná D na galerii stejného pohledu našla 44 správných prvních shod. Samotný MiewID při povolení všech pohledů našel 14 správných prvních shod z 71 a nula ze 42 dotazů s referencí pouze z jiného pohledu. `runs/gallery_cascade/queries.csv`

| Postup na top 20 | Správná první identita z 71 | Správná a přijatá identita z 71 | Mylně přijaté nové identity z 277 dotazů |
|---|---:|---:|---:|
| MiewID | 14 | 4 | 11 |
| D | 34 | 33 | 22 |
| MiewID s výřezy a společnou vahou | 28 | 7 | 10 |
| MiewID s výřezy a vahami po pohledu | 28 | 7 | 10 |
| Kaskáda včetně jednotlivých skvrn | 28 | 7 | 10 |
| D s výřezy a vahami po pohledu | **37** | 32 | **9** |

Pro MiewID s výřezy vybral tuning u obou pohledů váhu výřezů 0,50. Pro finální srovnání jednotlivých skvrn vybral v obou případech váhu 0. U D s výřezy zvolil pro shora–shora váhu výřezů 0 a pro zprava–zprava 0,50. Fúze proti samotné D na stejných kandidátech našla čtyři nové správné první identity a jednu původní ztratila. Po odmítnutí na zmrazeném prahu měla o jedno správné přijetí méně a o 13 mylných přijetí nových dotazů méně. Hodnoty měří práci s galerií na známém splitu. `runs/gallery_cascade/metrics.json`

## Opakování

```bash
cd /workspace
export PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.spot_segmentation.gallery_cascade
```
