# 48 – Určení hranic mločích identit podle žluté kresby

Výchozí dekodér z experimentu 45 využívá pořadí exportu. Porovnáváme ho s mírnější penalizací vícesnímkové skupiny u mloka se známou referencí, s logistickou regresí pro sousední fotky a s kombinací obou úprav. Všechna porovnání používají stejnou sadu dotazů a stejné reference v dané simulaci. [Výchozí dekodér a Kaggle 0,76675](../salamander_order/README.md)

## Jak proběhlo měření

Číselná pásma po 36 identitách střídavě připadají tréninku, ladění a závěrečné kontrole. Všech 1 388 označených snímků se rozdělilo na 486 snímků 204 jedinců, 477 snímků 190 jedinců a 425 snímků 193 jedinců. Každý simulovaný blok se dekóduje samostatně, aby odstranění ostatních pásem nevytvořilo falešné sousedství. ARI počítáme přes všechny dotazy daného běhu dohromady. `split.csv`

Při simulaci skrýváme všechny fotky přibližně 18 % identit. U ostatních vícesnímkových jedinců ponecháme buď jeden dotaz jako v experimentu 45, nebo až polovinu jejich snímků. Jednosnímkové identity můžou připadnout do galerie či mezi dotazy. U obou režimů zkoušíme původní pořadí fotek uvnitř skupin i pořadí podle názvu souboru. Fit a ladění využívají každý čtyři náhodná rozdělení, závěrečné měření šest dalších. Opakovaná měření sdílejí jedince uvnitř své části. Vlastní hranice oddělených pásem při simulaci známe, v soutěžní inferenci dekódujeme celý souvislý test.

Logistická regrese se učí na unikátních sousedních párech trénovacích simulací. Vidí archivované globální skóre, známé pohledy, shodu dne, překryv těla, Dice žlutého pigmentu a počet geometricky odpovídajících bodů SIFT. Pro stejný pohled shora nebo z boku využívá zarovnání z experimentu 41. Chybějící měření kresby má samostatný příznak. Od logitu odečteme logaritmus trénovacího poměru tříd a skóre omezíme na interval −7 až 7. V dekodéru nahrazuje původní skóre obrazu a data mezi sousedy. Pravidla pro porovnání s referencemi a penalizace poklesu přípony souboru jsou společné všem variantám. [Zarovnání masek](../post40/salamanders.py) · [Implementace experimentu](run.py)

Na ladicích identitách volíme nejvyšší průměrné ARI přes oba režimy a obě řazení. Původní penalizace známé skupiny je 4,2 za každou další fotku, v mírnější variantě zkoušíme 1, 2 a 3. Naučené skóre násobíme vahou 0,5, 1 nebo 2. Dodatečná kontrola vynechává znaky ze zarovnání při téže penalizaci a váze jako plná kombinace. Doplňková úloha bez pořadí měří průměrnou přesnost (AP) na sjednocených top 12 globálních sousedech každé z 425 závěrečných fotek, po vyřazení samotného dotazu. Model pro tento test využívá obraz a pohled bez data a pořadí. `tuning.csv` · [Každý závěrečný běh](evaluation.csv)

Z kořene projektu lze měření zopakovat příkazem `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_boundary.run`.

## Výsledky na odložených identitách

| Varianta | Penalizace / váha regrese z ladění | Průměrné ARI | Zbytečně rozdělená sousedství na běh | Chybně spojená sousedství na běh |
|---|---:|---:|---:|---:|
| Původní dekodér | 4,2 / žádná | 0,47849 | 27,25 | 14,88 |
| Mírnější penalizace | 3 / žádná | 0,48423 | 27,08 | 15,29 |
| Naučené skóre včetně kresby | 4,2 / 2 | 0,60606 | 17,00 | 15,46 |
| Obě úpravy | 1 / 2 | **0,63098** | **15,67** | 15,21 |
| Kontrola kombinace s vynecháním geometrie kresby | 1 / 2 | 0,54438 | 19,75 | 21,42 |

Kombinace vyhrála už na ladění (0,68713). Na závěrečné sadě překonala původní metodu ve 22 z 24 srovnání. Když mají známí jedinci jen jednu dotazovací fotku, vyšlo ze čtyř variant nejlépe samotné naučené skóre s původní penalizací (průměr 0,73326 při řazení podle názvu a 0,55630 při původním pořadí). Při více dotazech známých identit vyhrála kombinace (0,73142 a 0,58100). Skutečnou směs v soutěžní sadě neznáme.

Regrese se učila na 1 276 různých párech, z nichž bylo 468 pozitivních. Geometrické porovnání bylo dostupné u 274 trénovacích párů a 151 z 688 sousedství testu. V úloze bez pořadí a data bylo z 3 866 kandidátů 120 skutečných shod. AP řazení stouplo z 0,42272 u samotného globálního skóre na 0,79871 u regrese s obrazovými příznaky a pohledem. Toto AP měří řazení kandidátních dvojic. MiewID je převzatý z dřívějšího tréninku na galerii, v níž bylo zastoupeno 112 ze 193 závěrečných identit. Rozdělení pro novou regresi a její ladění je disjunktní.

## Kontrola na souvislé sekvenci

Pro první čtyři seedy jsme spojili dotazy a reference ze všech číselných pásem do jediné posloupnosti. Oba dekodéry běžely přes celý rozsah identit bez informace o hranicích pásem. ARI jsme počítali pouze pro dotazy ze závěrečných identit. Průměr přes 16 kombinací se zvýšil z **0,48982 na 0,62482** (14/16 zlepšení). Při dalším omezení měření na dotazy identit, které nebyly v původní galerii MiewID, vyšlo **0,52047 → 0,70411**. Pořád jde o opakované lokální simulace z označených fotek. `full_sequence.csv`

## Soutěžní kandidát

Export vychází z odevzdání 58881112 za 0,76675. U 689 mloků mění 81 rozhodnutí mezi sousedními fotkami, přidává 123 spoluzařazených párů a odebírá 90. Počet mločích shluků klesl z 531 na 496. Souhlasí všech 69 silných referencí z auditu 44. Jde pouze o kontrolu konzistence, protože MiewID je součástí obou postupů. Tři ostatní druhy jsou převzaté beze změn. `submission_salamander_boundary.csv` · `metrics.json`

Odevzdání 58883188 získalo veřejné ARI **0.76965**, změna +0.00290 proti 0.76675 ve stejné větvi. Poznámka byla `exploited`. Stažené CSV je totožné s místním exportem. [Potvrzení Kaggle](kaggle_result.json)
