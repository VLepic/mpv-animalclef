# 42 – Kde se ztrácejí shody rysů

Na stejných 384 snímcích 36 rysů jako v experimentu 37 má současná soutěžní větev lokální ARI **0,37264**. Při vyhledávání napříč všemi pohledy má zmrazený MiewID v první dvacítce další snímek téhož jedince u **344 z 372** způsobilých dotazů. Největší prostor pro další pokus má ověření shody mezi různými či neurčenými pohledy. [Výchozí metoda](../../docs/methods/37_rysi_sift_hardnet.md)

## Jak často se najde správný jedinec

Každý dotaz hledá jednotlivé fotografie podle kosinu galerijně dotrénovaného MiewID, bez použití identit při řazení. Podíl počítáme jen pro dotazy s dalším snímkem stejného jedince v příslušné sadě. Při hledání uvnitř holdoutu vylučujeme samotný dotaz.

| Kde hledáme | Způsobilé dotazy z 384 | Shoda v top 1 | Shoda v top 5 | Shoda v top 20 |
|---|---:|---:|---:|---:|
| Samostatná označená galerie (1 256 fotek), všechny pohledy | 226 | 167 | 188 | 203 (89,8 %) |
| Ostatní fotky holdoutu, všechny pohledy | 372 | 288 | 322 | 344 (92,5 %) |
| Ostatní fotky holdoutu, stejný známý bok | 246 | 189 | 217 | 234 (95,1 %) |

Dvanáct jedinců má na holdoutu po jedné fotce. U opakovaných jedinců vychází průměr úspěšnosti top 20 s rovnou vahou každého rysa na **74,3 %**. Po vynechání dotazů dvou nejčastějších rysů (05 a 62), při zachování původní nabídky kandidátů, je to 136 ze 164 fotek (82,9 %). Galerijní výsledek se týká známých identit a encoder už byl na galerii dotrénován. `queries.csv` · `by_identity.csv`

## Jaké shluky kandidáti umožňují

Začínáme od jednotlivých fotek. Pár se do grafu dostane, pokud jej vybere alespoň jeden směr hledání. Pro diagnostiku pak ponecháme všechny hrany mezi fotkami stejné skutečné identity a spojíme každou souvislou komponentu. ARI měříme na všech 384 fotkách. Tento výpočet využívá správné odpovědi a ukazuje mez dosažitelnou dokonalým rozlišením těchto párů. V produkci druhý průchod navazuje na již vytvořené shluky HSU, proto může mít celá pipeline vyšší skóre než izolovaný stejnoboční graf.

| Kandidáti | Unikátní páry k ověření | Přímé správné páry | Správné páry spojené i přes jiné snímky (z 13 781) | ARI se znalostí identit |
|---|---:|---:|---:|---:|
| Stejný bok, top 12 jako v produkčním druhém průchodu | 2 346 | 1 022 | 2 267 | 0,24242 |
| Stejný bok, top 20 | 3 665 | 1 377 | 2 294 | 0,24503 |
| Všechny pohledy, top 12 | 3 432 | 1 911 | 13 550 | 0,98962 |
| Všechny pohledy, top 20 | 5 542 | 2 916 | 13 633 | **0,99336** |

Při novém sestavení grafu top 20 na 176 fotkách bez rysů 05 a 62 dosahuje stejné ideální ověření ARI **0,96377**. Současné hotové predikce na těchto fotkách mají ARI **0,44902**. Vysoká mez přetrvává i mimo nejčastější dva jedince. `oracle.csv`

## Kde přichází o shody současná metoda

V produkčních predikcích zůstává oddělených 9 765 párů stejného rysa. U 8 150 (83,5 %) má nejméně jedna fotka čelní, zadní nebo neurčený pohled. U 822 jde o opačné boky a u 793 o stejný známý bok. Současně je ve společných shlucích 750 párů různých jedinců.

U skutečně skórovaných stejnobočních kandidátů top 12 jsme ověřili shodu všech 2 346 dvojic s archivovaným během. Z 271 správných párů ležících před druhým průchodem v různých shlucích jich 253 nedosáhlo prahu LightGlue + HardNet. Z 18 nad prahem jich po průchodu zůstalo oddělených šest. Dalších 11 podprahových párů se spojilo nepřímo. `metrics.json`

Další praktický pokus je ověřovat kandidáty MiewID top 12 ze všech pohledů. Už tato šířka poskytuje téměř celý naměřený potenciál za 3 432 porovnání. Ověření párů je vhodné kalibrovat na oddělených identitách a sledovat zvlášť páry s neurčeným pohledem. Vedle ARI je důležitý počet chybných spojení po sloučení celých shluků, protože i jediná chybná hrana může spojit dvě velké skupiny.

Z kořene projektu lze audit zopakovat příkazem `OPENBLAS_NUM_THREADS=1 python -m experiments.lynx_candidate_audit.run`. Využívá archivované embeddingy a párová skóre. [Implementace](run.py)
