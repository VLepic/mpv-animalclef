# Kontrastivní embedding jednotlivých skvrn a malých výřezů

Navazující experiment měří přínos zmrazeného embeddingu uvnitř původních shluků HSU za 0,60411. [Doplňkový signál k HSU](HSU_SPOT_EVIDENCE.md)

Vytrénovali jsme dva malé modely pro mloky. Oba dostávají výřezy 32 × 32 z původních masek LAB/Otsu a vracejí 64rozměrný normalizovaný embedding. První model vidí obrys jedné izolované skvrny. Druhý model vidí masku výřezu se 3–5 skvrnami a mapu jejich středů. Shodu celých fotek počítáme jako průměr tří nejlepších vzájemných shod deskriptorů. [Kód tréninku a měření](learn_spots.py) · [Předchozí pokus s výřezy](PATCH_RESULTS.md)

## Pozitivní a negativní dvojice

- Vycházíme výhradně z trénovací galerie s 560 snímky a 353 identitami. Při syntetické kladné dvojici dvakrát nezávisle pozměníme stejný výřez. Používáme mírné natočení, posun, změnu měřítka, úpravu hranice a šum.
- Doplňujeme dvojice ze dvou skutečných snímků stejného jedince a stejného pohledu. Vzájemné shody výřezů ověříme podobnostní transformací v souřadnicích originálu pilotního výřezu, s nejméně pěti inliery a alespoň polovinou vzájemných shod. Tím vzniklo **937 automaticky odhadnutých korespondencí** v 86 dvojicích fotek ze 118 snímků. Jejich přesnost vůči ručně anotovaným korespondencím jsme neměřili. `runs/learned_spots/gallery_positive_pairs.csv`
- V dávce používáme vždy 96 různých jedinců. Kladná dvojice je na diagonále matice kosinových podobností. Ostatní výřezy v dávce pocházejí z jiných jedinců. Symetrická kontrastivní ztráta penalizuje záměny výřezů s vysokou podobností. Každý model má 12 epoch po 50 krocích. Z 57 600 kladných losování připadlo 4 901 na dvě různé fotky. Použili jsme AdamW s LR 0,0008 a teplotu 0,09. [Podobný princip v SimCLR](https://proceedings.mlr.press/v119/chen20j.html)

## Měření

Předchozí test vybírá top 20 galerijních fotek stejného pohledu přes MiewID. Porovnáváme různé metody na přesně stejných kandidátech. Váhy fúze s D i prahy odmítnutí pro shora a zprava vybíráme jen na ladicí roli. Holdout obsahuje 71 dotazů se správnou referencí stejného pohledu a 277 dotazů nových identit. Dalších 42 známých dotazů má referenci jen v jiném pohledu a patří do samostatné větve. Počítáme správnou první identitu před prahem a správné i mylné přijetí po prahu. Jde o průzkumné měření při vyhledávání ve známé galerii. Protože model trénuje na galerii, známé identity se s tréninkem záměrně překrývají, zatímco dotazové snímky patří do oddělených rolí. [Protokol a kontroly](GALLERY_CASCADE.md) · `runs/learned_spots/metrics.json`

| Skóre nad stejným top 20 | Správná první ze 71 | Správná a přijatá ze 71 | Mylná přijetí z 277 nových |
|---|---:|---:|---:|
| D | 34 | 33 | 22 |
| D + původní výřez se 3–5 skvrnami | 37 | 32 | 9 |
| Jedna skvrna, přímé srovnání obrysů | 23 | 9 | 21 |
| Jedna skvrna, trénovaný embedding | 34 | 18 | 11 |
| Výřez se 3–5 skvrnami, trénovaný embedding | 23 | 7 | 16 |
| D + původní jedna skvrna | 38 | 34 | 14 |
| D + trénovaný výřez se 3–5 skvrnami | 39 | 33 | 11 |
| D + trénovaný embedding jedné skvrny | **41** | **36** | **13** |

U nejlepšího řazení volí ladění váhu embeddingu jedné skvrny 0,50 pro shora a 0,75 pro zprava. Na holdoutu tak vyšlo 14 ze 23 správných prvních identit shora a 27 ze 48 zprava. Na stejném top 20 mělo D 13 ze 23 a 21 ze 48. Správná reference se v top 20 nachází jen u 43 ze 71 dotazů. Plná D při prohledání všech galerijních fotek stejného pohledu má 44 správných prvních identit. Výsledky proto dokládají přínos k řazení omezeného shortlistu. Dopad na širší vyhledávání, výsledné shluky a soutěžní ARI zůstává otevřený. `runs/learned_spots/winners_d_and_learned_single.csv` · `runs/gallery_cascade/metrics.json`

## Opakování

```bash
cd /workspace
export PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.spot_segmentation.gallery_cascade
/opt/venv/bin/python -m experiments.spot_segmentation.learn_spots
```
