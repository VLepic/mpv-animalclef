# Ověření želvích sloučení dvou fotek se třemi ze stejného dne

Obě největší změny na soutěžních želvách v [kandidátu 172](../172_turtle_stable_head_merges/README.md) spojí vždy dvě fotky se třemi. Po sezónním kroku 75 se v cíleně zředěných sadách podařilo obdobným spojením přiřadit **462 různých dvojic správně ze 462**. Tyto dvojice patří 18 želvám. Kontrola používající pouze obě tělové reprezentace zachytila 461 stejných dvojic. Pro danou velikost skupin získáváme další doklady přenosu. Většinu spojení již vysvětluje podobnost těla. `shape_summary.csv` · `unique_known_pairs.csv`

| Výchozí shluky | Znaky | Správné / různé páry 2+3 | Želvy | Různá úplná sloučení pěti fotek | Zlepšení / všech 224 sestav | Průměrná změna želvího ARI na známých fotkách |
|---|---|---:|---:|---:|---:|---:|
| Před 75 | Tělo | 521 / 521 | 17 | 162 | 126 / 224 | +0,01550 |
| Před 75 | Tělo, hlava a směr | 521 / 521 | 18 | 161 | 124 / 224 | +0,01557 |
| Po 75 | Tělo | 461 / 461 | 18 | 122 | 100 / 224 | +0,01105 |
| Po 75 | Tělo, hlava a směr | 462 / 462 | 18 | 123 | 100 / 224 | +0,01114 |

V ostatních sestavách zůstalo ARI při omezení na skupiny 2+3 stejné. Na nových výchozích panelech A a B se po 75 zlepšilo v 19 a 6 ze 32 výběrů. Ve výběrech z původního řídkého panelu se známé ARI nezměnilo ani jednou. Před 75 mají obě metody stejný součet 521, každá ale přidává deset správných párů, které druhá nezachytila. Kontrola všech velikostí skupin směrového modelu po 75 zlepšila známé ARI v 208 z 224 sestav, v průměru o 0,03196. `by_panel.csv` · `replicates.csv`

## Co bylo nové oproti pokusu 170

V předchozích zředěných sestavách přímo dokládalo tvar 2+3 dvanáct správných různých párů dvou želv. **Všech 462 zdejších párů po 75 je pro tento tvar nových a ze zdejších 18 želv se 17 objevuje u tohoto tvaru poprvé.** Při porovnání se všemi velikostmi sloučení v pokusu 170 už mělo dřívější doklad všech 18 želv. Nových v tomto širším porovnání je 152 párů. Novými sestavami se mění snímky a velikosti jejich skupin. Další nezávislou populaci želv toto opakované čerpání nevytváří. `../170_turtle_same_day_consensus/analogues.csv` · `shape_pairs.csv.gz`

Po 75 se první úplná soutěžní dvojice skupin (174 a 86) spojila znovu v **78 z 88** sestav, které obsahovaly obě původní skupiny. Druhá (5 a 58) se zopakovala v **76 z 85**. Před 75 byly poměry 60/71 a 71/83. Tato čísla měří citlivost na okolní fotografie. Skutečné soutěžní identity zůstávají skryté. `competition_contexts.csv`

## Přínos směrového modelu na původních nezředěných sadách

Na plných označených A a B dohromady přidala po 75 při shodné agregaci a omezení na jeden den samotná tělová regrese 50/50 správných párů. Stejných 50 poskytly kontrolní regrese s původním hlavovým adaptérem a s oběma hlavovými adaptéry bez směrových interakcí. Směrový model přidal **54/54**. Všechny čtyři dodatečné páry pocházejí od jedné želvy t301 v uspořádání 1+4. V přirozených směsích A/B pocházejí všechny tři hodnotitelné dodatečné dvojice od téže želvy. V celé soutěži obě tělové reprezentace při stejném pravidle podporují 18 z 22 změn. Čtyři dodatečné páry směrového modelu vznikají jedním sloučením 1+1 a jedním 1+3. Obě soutěžní sloučení 2+3 podporují tělový i směrový model. `full_ablation.csv` · `full_ablation_changes.csv`

## Jak měření zopakovat

Každá ze sedmi původních populací poskytuje 32 opakování pro každý ze dvou výchozích stavů, celkem 448 sestav po 500 fotkách. Horní mez dvě nebo tři fotografie na skupinu a výběr soutěžních skupin používají pevné semeno. Převzaté skupiny se při zředění zmenší. V každé sadě poté znovu počítáme obrazové sousedy, pravděpodobnosti i vzájemně nejlepší skupiny. Známou identitu má 146 až 367 fotek na sestavu. Ostatní fotky ovlivňují sousedy a výběr partnera. Při obnově na všech sedmi plných panelech a soutěži se v obou výchozích stavech přesně zopakovaly původní skupiny varianty 172. [Předem zaznamenaný protokol](protokol.md) · `reproduction.csv` · [Implementace](../turtle_two_three_heads.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_two_three_heads
```
