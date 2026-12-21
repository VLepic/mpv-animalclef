# 41 – Audit mločích skvrn, rysí galerie a dvojí potvrzení u želv

Lokální pokus z 24. 11. 2026 vychází z odevzdání 58823759 (veřejné ARI 0,60873). Každý ze tří holdoutů má 384 označených snímků. Na soutěžních fotkách známe pouze změny predikcí. Výchozí audit a hypotézy

## Mloci

Uvnitř již vytvořených shluků stejného horního pohledu testujeme rozpory ve žluté kresbě. Snímek srovnáme podle hlavní osy masky těla na plátno 224 × 224. Pro pár vyzkoušíme oba směry osy a transformaci z RGB bodů SIFT, pokud má aspoň čtyři prostorově rozložené inliery. Volíme nejlepší Dice (dvojnásobek průniku žlutých pixelů dělený součtem ploch jejich masek) ve společné viditelné části při IoU těla aspoň 0,55. Pokud chybí použitelné zarovnání, pár nemůže dát zákaz spojení.

Práh Dice 0,25889 je pátý percentil 69 zarovnatelných pozitivních párů ze 116 dostupných na ladění. Jejich identity jsou oddělené od holdoutu. Zákaz vyžaduje zároveň nízké skóre naučených skvrn pod původním prahem pro horní pohled, méně než 24 shod D a rozdílné přiřazení metodou D. Podskupiny sjednocujeme od nejsilnějších vazeb (nejprve souhlas shluku D, poté počet shod D, Dice a embedding). Spojení nesmí překročit žádný zdokumentovaný zákaz. Tento postup může jediný párový zákaz přenést na řadu nepřímých vztahů.

Na holdoutu vzrostlo ARI **0,46317 → 0,46773**. Rozdělily se dvě původně smíšené skupiny o čtyřech a pěti fotkách, zmizelo **7 chybných a 0 správných párů**. Všech 11 čistých vícesnímkových shluků horního pohledu zůstalo pohromadě. Na testu se rozdělily tři shluky a ubylo 667 spoluzařazených dvojic.

Největší skupina se rozpadla na **35 + 11 + 6**. Deset přímých zákazů vedlo k odebrání 661 z původních 1 326 párových vztahů. Žádný z odebraných párů neměl 24 nebo více shod D. Na vizuálním přehledu souhlasí například kresba páru 5565 / 5567 (205 shod D, Dice 0,86). Na opačných stranách nově navržené hranice zůstaly i dvojice s částečnou podobností kresby, například 5764 / 5855 (11 shod D, Dice 0,52). U slabé shody 5815 / 5842 se navíc liší zarovnání osy. Vizuální kontrola nenahrazuje pravé identity. `salamanders/cluster52.jpg` · `salamanders/align_1.jpg` · `salamanders/align_2.jpg`

Při vynechání jedné fotky jsme 52krát znovu rozdělili zbývajících 51 a porovnali jejich vzájemné vztahy s plným návrhem. Ve 20 případech se rozdělení zbývajících snímků změnilo, nejvíce u 474 párů. Při prahu z 2,5. a 10. percentilu se proti hlavnímu návrhu změnilo 156 a 276 párových přiřazení. Pro Kaggle toto rozdělení zatím nedoporučujeme. `salamanders/metrics.json` · `salamanders/stability.json` · `salamanders/test_pairs.csv`

## Rysi

Používáme zmrazený MiewID z HSU. Pro každý levý nebo pravý bok spočítáme nejlepší shodu s každou galerijní identitou stejného pohledu. Práh maxima a odstupu od druhé identity kalibrujeme na 341 bočních fotkách 25 jedinců z role tuning mimo identity holdoutu, z toho 146 fotek známých jedinců. Z šesti odstupů vybereme nejvíc správných přijetí při nulovém počtu chybných na ladění. Vyšlo 87 správných přijetí, kosinus nad 0,57619756 a odstup alespoň 0,15. Jeden původní shluk může získat kotvu jen při shodě všech přijatých fotek na jedné identitě. Dva shluky lze spojit přes opačné boky stejné kotvy, každý původní shluk nejvýše jednou. Výchozí shluky jsou přesně ty z rysího HardNetu 10×. Rozdělení identit pro kalibraci platí pro nové pravidlo. MiewID je dříve galerijně dotrénovaný model.

Na holdoutu vzniklo jediné sloučení přes galerijního rysa 28, **2 správné dvojice levý–pravý bok, 0 chybných**. ARI **0,37264 → 0,37280**. Kotvu dostalo 68 bočních fotek. Dvě přiřazení byla chybná, obě mezi 83 bočními fotkami rysů nepřítomných v galerii. Tato přiřazení nevedla k chybnému sloučení. Fotky s neznámým pohledem nebyly použity jako kotvy a v nových dvojicích na holdoutu se nevyskytly. Na soutěžních fotkách bylo přijato 78 kotev, výsledkem je **0 sloučení**. `lynx/metrics.json` · `lynx/calibration.csv` · `lynx/test_anchors.csv`

## Želvy

Výchozí želví HardNet 6× dává lokální ARI 0,70225. Používáme stejné kandidáty přes všechny pohledy a zmrazené prahy z experimentu 40. U dvojice vícečlenných shluků vyžadujeme dva přímé páry s regresí nad prahem, s různými fotkami na obou stranách. Sílu návrhu určuje slabší z nejlepších dvou nezávislých potvrzení. U singletonu musí stejný pár projít regresí a dosáhnout aspoň pěti prostorových bodů HardNetu. Přísnější kontrola vyžaduje geometrickou podporu aspoň u jednoho přijatého páru i mezi vícečlennými skupinami. Každou skupinu lze použít nejvýše jednou v průchodu.

| Další průchod po HardNetu | Lokální ARI | Nové správné / chybné dvojice na holdoutu | Soutěžní sloučení / přidané dvojice |
|---|---:|---:|---:|
| Samotný HardNet podruhé | 0,75985 | 233 / 0 | 2 / 4 |
| Samotný MiewID | 0,80562 | 433 / 0 | 0 / 0 |
| Původní regrese B | 0,83183 | 554 / 0 | 7 / 149 |
| Dvě nezávislá potvrzení | 0,82693 | 531 / 0 | 0 / 0 |
| Dvě potvrzení + geometrie | 0,80783 | 443 / 0 | 0 / 0 |

Z 531 správně doplněných lokálních dvojic patří 345 želvě t213, 98 želvě t242 a 88 želvě t090. Pravidlo vyřadilo všech sedm soutěžních spojů z regrese, včetně dvou vícečlenných návrhů s několika potvrzeními sdílejícími koncovou fotku. Výsledné skupiny se shodují s odevzdáním 58823759. Neznáme správnost každého ze sedmi spojů samostatně. Druhý průchod čistého HardNetu na soutěžních datech přidává dva spoje singletonu s dvojicí (skóre 9 a 5). Přidané čtyři vztahy jsou zatím neoznačené. `turtles/metrics.json` · `turtles/test_hardnet_merges.csv` · `turtles/test_lr_merges.csv`

## Soutěžní ověření druhého průchodu HardNetu

Odevzdání **58825368** dosáhlo veřejného ARI **0,60948** proti **0,60873** u výchozího odevzdání 58823759 (+0,00075). V obou případech se k původní dvojici připojila jedna želví fotografie. Počet predikovaných želvích identit klesl ze 185 na 183 a přibyly čtyři páry. Na přehledu všech šesti snímků je u druhé trojice část kresby hůře viditelná. Veřejné skóre měří společný dopad obou sloučení. Kaggle potvrdil dokončení a prázdnou poznámku, SHA256 staženého souboru odpovídá místnímu CSV o 2 409 řádcích. `turtles/competition_hardnet2/submission_turtle_hardnet_second.csv` · `turtles/competition_hardnet2/review.jpg` · [Výsledek Kaggle](turtles/competition_hardnet2/kaggle_result.json)

## Opakování

Z kořene projektu s původní galerií a archivovanými výstupy:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m experiments.post40.lynx
python -m experiments.post40.salamanders
python -m experiments.post40.stability
python -m experiments.post40.turtles
```
