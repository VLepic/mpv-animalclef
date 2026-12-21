# 33 – Ještěři, lokální graf HSU Lab a kontrola břišních skvrn

Pokus z 19. 11. 2026 na 274 soutěžních snímcích TexasHornedLizards. Srovnáváme dosavadní registraci, lokální reprodukci pravidel fáze D z práce Chen, Shen a Hsu a kombinaci jejich grafu s naším ověřením kresby. Skóre obou matcherů jsme vytvořili z původních soutěžních fotek. Pravé identity ještěrů v metadatech chybějí. Lokálně měříme strukturu shluků a původ přidaných spojení. [Článek HSU Lab, §3.4 a tabulka 12](https://ceur-ws.org/Vol-4283/paper327.pdf#page=12) · [Předchozí audit článku](32_animalclef_hsu_lab.md)

## Výřezy a lokální shody

SAM 3.1 dostal fotku orientovanou podle EXIF s delší stranou nejvýše 1 024 px. U všech 274 získal masku zvířete. U 273 snímků stačil prompt `horned lizard`, u snímku 15275 zabral `lizard`. Ořízli jsme obdélník kolem celé masky a začernili pozadí. Před výpočtem deskriptorů jsme každý výřez doplnili na čtverec a přepočítali na 512 × 512 px. `../../experiments/results/07_lizard_hsu_graph/crops/manifest.json`

ALIKED-n16 a OpenCV RootSIFT mají limit 1 024 bodů na snímek. Na všech 37 401 neuspořádaných dvojicích používáme příslušné váhy LightGlue, všech devět bloků a skóre vzájemných shod nad 0,50. Dávkový výpočet používá FP16 a normalizaci pravděpodobností v FP32. U SIFT předáváme modelu také měřítko a úhel každého bodu. Skladba modelů odpovídá popisu HSU Lab. Lokální běh používá SAM 3.1 a SIFT z LightGlue s backendem OpenCV. `../../experiments/results/07_lizard_hsu_graph/aliked_matches.json` · `../../experiments/results/07_lizard_hsu_graph/sift_matches.json`

## Tři varianty

1. **Dosavadní graf.** Ještěří shluky z kombinovaného odevzdání 58527761. Využívají geometrické ověření kresby a u jednoho trojčlenného shluku registraci přes prostřední snímek. [Odevzdání 58527761](30_submission_graf_rysi_registrace_jesteri.md)
2. **Pravidla HSU Lab.** Přidáme hranu pro ALIKED ≥ 50 a SIFT ≥ 20, pro ALIKED ≥ 45 a SIFT ≥ 35 nebo pro SIFT ≥ 85. Shluky odpovídají souvislým komponentám grafu. [Pravidla z tabulky 12](https://ceur-ws.org/Vol-4283/paper327.pdf#page=12)
3. **HSU Lab s kontrolou skvrn.** Zachováme dosavadní ověřené shluky a přidáme nové hrany, pokud projdou registrací a kontrolou skvrn. Afinní transformaci s jednotným měřítkem odhadujeme pomocí RANSAC z bodů LightGlue s jistotou alespoň 0,65 uvnitř masky zúžené o 6 px. Vyžadujeme nejméně 12 geometricky ověřených bodů, nejméně polovinu vstupních shod a pokrytí konvexním obalem alespoň 1,8 % obrazu v obou snímcích. Po zarovnání požadujeme kosinus map tmavých skvrn alespoň 0,50 v překryvu masek. Stačí ověření jedním z obou matcherů. Complete linkage vyžaduje podporu každé dvojice uvnitř výsledného shluku. [Původní ověření skvrn](27_jesteri_lokalni_shody.md) · [Kód shlukování](../../experiments/run_hsu_lizard.py)

## Lokální výsledky

| Varianta | Shluky | Samostatné snímky | Největší shluk | Dvojice ve stejném shluku | Nové dvojice vůči dosavadnímu grafu |
|---|---:|---:|---:|---:|---:|
| Dosavadní graf | 261 | 249 | 3 | 14 | 0 |
| Pravidla HSU Lab | 213 | 174 | 7 | 100 | 86 |
| **HSU Lab s kontrolou skvrn** | **248** | **225** | **3** | **29** | **15** |

Graf podle pravidel článku má 94 přímých hran. Po výpočtu jsme jeho shluky srovnali s grafem z publikovaných matic v předchozím auditu. Shoduje se 99 ze 100 dvojic uvnitř shluků. Třicet z 94 nově spočítaných hran prošlo kontrolou skvrn, z toho 16 vůči dosavadnímu grafu navíc. Complete linkage jednu z těchto 16 hran vyřadilo kvůli chybějící podpoře další dvojice v navrženém shluku. Obě nové varianty zachovaly všech 14 původních dvojic. `../../experiments/results/07_lizard_hsu_graph/comparison.csv` · `../../experiments/results/07_lizard_hsu_graph/pair_scores.csv` · [Předchozí audit](32_animalclef_hsu_lab.md)

U dvojic 15314 / 15327 a 15409 / 15425 potvrdil registraci a kresbu pouze SIFT. Všechny přímé hrany podle tabulky 12 splnily aspoň jedno kombinované pravidlo s ALIKED. Dříve podezřelá dvojice 15286 / 15407 dostala 456 shod ALIKED a 172 SIFT, takže podle článku tvoří přímou hranu. Kosinus skvrn vyšel 0,350 po registraci s ALIKED a 0,407 se SIFT. Varianta s kontrolou skvrn ji rozdělila. `../../experiments/results/07_lizard_hsu_graph/diagnostic_pairs.csv` · `../../experiments/results/07_lizard_hsu_graph/metrics.json`

Pro Kaggle jsme zvolili variantu s kontrolou skvrn. Čas na RTX 5070 Ti byl 77 s pro segmentaci, 226 s pro ALIKED a 242 s pro SIFT. Vyhodnocení a export na CPU trvaly 4 s. Špička alokované paměti PyTorch při párování byla 1 930 MiB. Shody dávkového LightGlue jsme ověřili na čtyřech kontrolních dvojicích pro každý deskriptor. Největší rozdíl jistoty proti nativnímu FP16 výpočtu byl 0,0080. Prošlo všech 49 projektových testů. `../../experiments/results/07_lizard_hsu_graph/submission_lizard_hsu.csv` · `../../experiments/results/07_lizard_hsu_graph/submission_lizard_hsu_spots.csv`

## Kaggle

Odevzdání **58529085** má veřejné ARI **0,47044**, tedy **+0,03146** proti 0,43898 u odevzdání 58527761. Export se skládá z 274 nových ještěřích predikcí a 2 135 predikcí ostatních druhů z odevzdání 58527761. Kaggle API vrátilo stav `COMPLETE` a SHA256 staženého CSV se shoduje s místním souborem. [Odevzdání na Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · [Ověření skóre a hashe](../../experiments/results/07_lizard_hsu_graph/kaggle_result.json)

Kaggle uložil následující poznámku.

> Texas horned lizard graph adapted from Chen, Shen and Hsu (2026). ALIKED and SIFT matches recomputed from images, with our affine and belly-spot verification. https://ceur-ws.org/Vol-4283/paper327.pdf

## Reprodukce

```bash
PYTHONPATH=/workspace/models/sam3_runtime_dependencies /config/home/.venvs/sam3/bin/python experiments/prepare_hsu_lizard_crops.py
PYTHONPATH=/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch python experiments/hsu_lizard_matching.py
python experiments/run_hsu_lizard.py
```
