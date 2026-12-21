# 49 – Ověření žluté kresby u mloků bez exploitu pořadí

Na pevném holdoutu 384 fotek 208 mloků jsme znovu naučili obrazovou část experimentu 48. Vynechali jsme pořadí exportu, název souboru, datum i sekvenční dekodér. Výchozí shluky odpovídají mločí části odevzdání s veřejným skóre 0,60948 za všechny druhy. Samostatně jsme ověřili i lokální variantu HardNet 10× z experimentu 39. [Předchozí experiment](../salamander_boundary/README.md) · [Výchozí odevzdání](../post40/README.md) · [HardNet](../../docs/methods/39_mloci_zelvy_hardnet.md)

## Postup měření

- K tréninku regrese jsme použili 338 fotek 190 jedinců, k výběru prahů dalších 332 fotek 189 jedinců. Identity těchto dvou sad i hodnoceného holdoutu se vzájemně vylučují. Identifikátor fotky slouží k načtení jejích dat. Řazení podle SHA256 obsahu zajišťuje stejný výsledek při přeházení vstupních řádků. Používáme původní encoder MiewID, při jehož dřívějším dotrénování bylo v galerii 95 z 208 hodnocených identit. Tento encoder sdílejí porovnávané obrazové varianty. `split.csv`
- Kandidáty tvoří sjednocení 12 nejbližších sousedů každé fotky podle kombinace MegaDescriptoru a MiewID. Regrese v kontrolní variantě využívá globální skóre a pohled. Plná varianta přidává dostupnost zarovnání, překryv masek těla, Dice žluté kresby a počet bodových shod SIFT po geometrické kontrole. Geometrii měříme pro stejný pohled shora nebo ze stejného boku. Pro 444 chybějících fotek jsme dopočítali embeddingy zmrazeným modelem. [Implementace](run.py)
- Pro slučování původních shluků vybíráme na kalibraci práh s nejvíce přijatými hranami při přesnosti alespoň 99 % a nejméně 20 hranách. V jednom průchodu lze každý původní shluk sloučit jednou. Samostatná varianta shlukuje propojené komponenty od nuly. Její práh maximalizuje ARI na kalibraci.
- Po výsledku slučování jsme doplnili průzkumný test dělení shluků. Změřili jsme všechny dvojice známé stejné identity v kalibraci, včetně dvojic mimo top 12. Z nich 110 mělo platné zarovnání. Hranu uvnitř výchozího shluku vyřazujeme, pouze pokud má platné zarovnání a skóre pod minimem těchto 110 dvojic (0,000236). Fotky zůstanou ve stejném shluku, pokud je spojuje alespoň jedna cesta ze zbývajících hran. Práh jsme určili na kalibraci, samotné rozhodnutí tuto variantu vyzkoušet následovalo po vyhodnocení slučování.

## Výsledky na 384 fotkách

| Varianta | ARI | Správně spojené dvojice | Chybně spojené dvojice |
|---|---:|---:|---:|
| Výchozí mločí shluky | 0,46317 | 170 | 132 |
| Výchozí shluky + slučování podle kresby | 0,46317 | 170 | 132 |
| Výchozí shluky + dělení podle kresby | **0,46382** | 170 | 131 |
| Samostatné shlukování, globální skóre a pohled | 0,15524 | 39 | 31 |
| Samostatné shlukování, včetně kresby | 0,38235 | 105 | 14 |
| HardNet 10× se slučováním i bez něj | 0,48190 | 179 | 132 |
| HardNet 10× + dělení podle kresby | **0,48256** | 179 | 131 |

Na holdoutu obsahoval seznam 3 405 kandidátních dvojic, z toho 124 správných shod. Přidání geometrie zvýšilo průměrnou přesnost řazení (AP) z 0,45137 na 0,79223. Plný model přijal 63 hran, z nichž 62 bylo správných. Všech 63 už spojovalo fotky téhož výchozího shluku. Z 258 skutečných dvojic rozdělených výchozí metodou se do kandidátů dostaly jen 4. Při dělení model vetoval tři přímé hrany. Po započtení nepřímých cest se oddělila jedna chybná dvojice. Rozdíl ARI činí +0,00065 na jediném holdoutu. `metrics.json` · `holdout.csv`

## Soutěžní data

Lokální export vychází z odevzdání 0,60948. U 689 testovacích mloků vyřadilo pravidlo šest přímých hran. Rozpadl se jediný pár a počet shluků stoupl ze 412 na 413. Ostatní druhy mají totožnou predikci. `submission_unordered_spots.csv`

Z kořene projektu lze experiment zopakovat příkazem `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_unordered.run`.

Odevzdání 58883201 získalo veřejné ARI **0.60948**, změna +0.00000 proti 0.60948 ve stejné větvi. Poznámka byla prázdná. Stažené CSV je totožné s místním exportem. [Potvrzení Kaggle](kaggle_result.json)
