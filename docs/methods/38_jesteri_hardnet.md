# 38 – HardNet na břišní kresbě ještěrů

Dne 24. 11. 2026 jsme na 274 soutěžních fotkách přenesli lokální deskriptor z rysího experimentu 37 na ještěry. Výchozím CSV bylo odevzdání 58823156 s veřejným ARI 0,60684. Ještěří větev v něm tvoří souvislé komponenty grafu shod ALIKED a RootSIFT s LightGlue. Lokální identita u všech 274 fotek chybí. [Rysí experiment](37_rysi_sift_hardnet.md) · [Výchozí ještěří graf](33_jesteri_hsu_sift_a_skvrny.md)

## Přenos bez dotrénování

Pro všech 37 401 dvojic jsme vyhodnotili předtrénovaný HardNet Liberty na stejných bodech v obou měřítkách. Použili jsme stávající SAM masky a výřezy doplněné na čtverec 512 × 512 px. Na jedné fotce vybíráme nejvýše 192 bodů SIFT uvnitř těla. HardNet dostává výřez 32 × 32 v orientaci bodu, se stranou 6× nebo 10× jeho velikosti. Po výběru vzájemných nejbližších deskriptorů s poměrem vzdáleností pod 0,85 ověřuje RANSAC shodu do 5 px. Bodové skóre vyžaduje rozložení shod alespoň ve třech buňkách o straně 32 px na každé fotce. Po zarovnání podle ověřených bodů porovnáváme mapu tmavých skvrn uvnitř obou masek. [Implementace a export](../../experiments/lizard_patch_matching/run.py)

- **Přidání vazby** vyžaduje bodové skóre alespoň 4 při 6× a 6 při 10×. V obou měřítkách musí být překryv alespoň 50 % a kosinová podobnost skvrn alespoň 0,50. Ke spojení dvou komponent vyžadujeme podporu všech dvojic přes jejich hranici.
- **Vyřazení přímé vazby** vyžaduje bodové skóre alespoň 6 při 6× a 8 při 10×, alespoň 50% překryv a podobnost skvrn pod 0,42 v obou měřítkách. Tím zkoušíme případy, kdy lze fotky geometricky zarovnat, ale kresba po zarovnání málo souhlasí. Prahy jsme zvolili jako experimentální pravidlo. Jejich přesnost na označených ještěrech neznáme.

## Výsledek na soutěžních fotkách

Všech 274 fotek poskytlo deskriptory. Podmínky pro přidání splnilo 28 dvojic a všechny už patřily do stejného shluku. Ze sedmi vyřazených přímých vazeb měly čtyři náhradní cestu přes jiné fotky. Počet shluků tak stoupl z **213 na 216** a počet dvojic zařazených do společného shluku klesl ze **100 na 97**. `../../experiments/lizard_patch_matching/run/metrics.json` · `../../experiments/lizard_patch_matching/run/pairs.csv`

| Rozdělená dvojice | Bodové skóre 6× / 10× | Podobnost skvrn 6× / 10× |
|---|---:|---:|
| 15223 / 15305 | 10 / 20 | 0,415 / 0,419 |
| 15251 / 15343 | 8 / 9 | 0,244 / 0,230 |
| 15280 / 15368 | 16 / 18 | 0,329 / 0,356 |

U dříve sporné dvojice 15286 / 15407 vyšlo bodové skóre 4 / 7 a podobnost skvrn 0,465 / 0,487. Pravidlo ji ponechalo ve společném shluku. Při vizuální kontrole byly patrné také rozdíly v poloze těla a nasvícení. Nízký souhlas po jediné geometrické transformaci má proto více možných příčin. Náhledy ukazují zarovnanou první fotku, druhou fotku a jejich barevný překryv. `../../experiments/lizard_patch_matching/run/review_1.jpg` · `../../experiments/lizard_patch_matching/run/review_2.jpg` · `../../experiments/lizard_patch_matching/run/review_3.jpg`

CSV obsahuje všech 2 409 ID ve správném pořadí. Změnila se tři přiřazení u ještěrů. Ověřili jsme shodu všech 2 135 řádků ostatních druhů s předchozím nejlepším CSV. `../../experiments/lizard_patch_matching/run/submission_lizard_hardnet.csv`

## Kontrola na Kaggle

Odevzdání **58823353** dosáhlo veřejného ARI **0,60449**, tedy **−0,00235** vůči 0,60684. Kaggle potvrdilo stav COMPLETE a prázdnou poznámku. SHA256 zpětně staženého souboru souhlasí s místním CSV. Pro pracovní základ zůstává výhodnější původní ještěří graf z odevzdání 58823156. Pokles hodnotí souhrnný dopad těchto tří rozdělení na veřejné části soutěže. Pravdivost každé dvojice zvlášť z něj určit nelze. [Ověřený výsledek](../../experiments/lizard_patch_matching/run/kaggle_result.json)

## Opakování

Z kořene projektu s uloženými maskami a grafem z experimentu 33:

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.lizard_patch_matching.run
```
