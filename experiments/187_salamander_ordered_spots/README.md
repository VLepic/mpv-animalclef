# 187 · Lze podle žlutých skvrn bezpečně spojit další mloky?

Společný model na původním holdoutu správně spojil mloka na snímcích 4674 a 4675. Na soutěži nezměnil žádnou skupinu ani nad 107, ani nad 146. Nad 146 vytvořil na plných označených panelech jen 2 správné nové vztahy z 11. Pokus proto nepřidal kandidáta na Kaggle. Všechny výsledky jsou lokální.

## Přímé shody a výsledné skupiny

Tabulka uvádí hlavní model, který kombinuje dosavadní obrazové příznaky s novým přiřazením skvrn. Přímé dvojice splnily práh nejméně dvou ze tří modelů. Sloupce pro 107 a 146 počítají jen vztahy, které nově vznikly přijatým sloučením. ARI počítáme ze všech označených snímků panelu, včetně ostatních pohledů. Jmenovatelem zlomku je počet navržených dvojic.

| Panel | Přímé, správně/celkem | Nové nad 107 | Δ ARI nad 107 | Nové nad 146 | Δ ARI nad 146 |
|---|---:|---:|---:|---:|---:|
| Původní holdout, 384 fotek | 37/37 | 1/1 | +0,002169 | 1/1 | +0,002157 |
| Nový panel 0, 689 fotek | 171/223 | 2/4 | +0,001308 | 1/10 | −0,001058 |
| Nový panel 1, 689 fotek | 115/116 | 7/7 | +0,006523 | 0/0 | 0 |
| Soutěž, 391 hřbetních fotek | 72 bez označení | 0/0 | — | 0/0 | — |

Na holdoutu bylo mezi 156 hřbetními fotkami celkem 66 pravých dvojic. Z 37 přímých shod byla po 146 jen jedna mezi odlišnými skupinami. Na novém panelu 0 bylo po 146 mezi odlišnými skupinami správných 27 ze 74 přímých dvojic. Požadavek na vzájemně nejbližší celé skupiny z nich vybral 1 správnou z 10 nově přidaných dvojic. Tři z devíti chyb opět spojily snímky, které už 146 proti 107 oddělil. Na novém panelu 1 byly všechny přímé shody již uvnitř skupin 146.

Na soutěži bylo nad 107 šest přímých dvojic mezi odlišnými skupinami. Pět již spojil 146. Zbývající dvojice 5767 a 5975 měla dva ze tří hlasů a spojovala skupiny s 52 a 1 členem. Důkaz pro tuto jedinou dvojici neověřuje identitu zbývajících 51 fotografií. `direct.csv` · `direct_external.csv` · `test_external_pairs.csv.gz`

## Přínos nových příznaků

Jednu dvojici započítáváme v každém souhrnu pouze jednou. Šest smíšených panelů kombinuje označené snímky s neoznačenými soutěžními fotkami. Přesnost a ARI na směsích lze určit pouze pro známé identity. Sloupec „soutěž“ udává všechny nově spojené páry po převodu na skupiny.

| Varianta | Plné panely nad 107 | Směsi nad 107 | Soutěž 107 | Plné panely nad 146 | Směsi nad 146 | Soutěž 146 |
|---|---:|---:|---:|---:|---:|---:|
| Dosavadní obrazové příznaky | 9/10 | 3/6 | 3 | 3/8 | 2/4 | 0 |
| Jen přiřazení skvrn | 4/6 | 1/1 | 0 | 3/13 | 0/3 | 0 |
| Společný model | 9/11 | 3/5 | 0 | 2/11 | 2/4 | 0 |
| Pevná geometrická hranice | 7/12 | 3/6 | 9 | 6/25 | 3/10 | 13 |

Medián kalibrační average precision na přímo měřitelných dvojicích byl 0,810 pro dosavadní příznaky, 0,561 pro samotné skvrny a 0,804 pro kombinaci. Po 146 se u jedinců mimo galerii podařilo navíc spojit původní holdoutovou dvojici (Δ ARI +0,00233). Na novém panelu 0 vznikly dvě chybné dvojice mimo galerii (−0,00137), nový panel 1 se nezměnil. Ve směsích po 146 nejvíce pomohl holdout s blízkými soutěžními sousedy (+0,00389 mezi označenými fotkami). Na panelu 0 s náhodně doplněnými soutěžními snímky se ARI snížilo o 0,00116. `evaluation.csv` · `summary.csv`

## Obrazové měření a kontrola přenosu

Ze staršího pokusu 63 přebíráme osu těla. Na každé narovnané hřbetní masce 112 × 36 bodů hledáme souvislé žluté oblasti s nejméně pěti pixely. Z 1 175 fotek (784 označených a 391 soutěžních) získáváme 22 778 oblastí, medián 19 na snímek. Nový výpočet zachovává podélné pořadí různých skvrn při jejich vzájemném přiřazení. V obou směrech osy a při pěti možných posunech porovnává příčnou polohu, tvar, velikost a odlišitelnost od jiných kandidátů. Pevná kontrola požaduje alespoň pět silných shod ze tří čtvrtin těla a pokrytí alespoň poloviny kratšího seznamu. Ve 32 syntetických kontrolách nad již extrahovanými skvrnami měl přesný obrat skóre 1,000 ve všech případech. Mírné zmenšení a posun měly medián 0,884, náhodná změna pořadí 0,216. Tento test prověřuje přiřazení skvrn po extrakci. `synthetic.csv`

V každém z devíti předem daných rozdělení učíme model na jiných identitách, než na kterých volíme práh a hodnotíme výsledek. Práh maximalizuje počet správných přímých dvojic při nejméně 97% kalibrační přesnosti a pěti správně zachycených identitách. Každá dvojice musí mít alespoň tři silné shody ze dvou podélných oblastí. Pro sloučení požadujeme vzájemně nejlepší skupiny podle nejslabší přímé dvojice, kladný náskok u obou skupin a nejvýše čtyři snímky na každé straně. Při hledání konkurenta zůstávají ve hře i větší plně hřbetní skupiny. Snímek v jiném pohledu činí skupinu nezpůsobilou. [Předem zapsaná volba a podmínky](protokol.md) · `thresholds.csv` · `group_votes.csv.gz` · `added_pairs.csv.gz`

První obrázek ukazuje správnou změnu na holdoutu, prostřední chybnou na novém panelu 0 a poslední jedinou přímou soutěžní dvojici mezi skupinami 146. Čáry spojují až šest nejsilnějších odpovídajících skvrn v souřadnicích těla. Zvláště na bocích vidíme, že podobně umístěné pigmentové oblasti mohou projít i dvěma různým mlokům. `priklady.png` · `correspondences.csv.gz`

## Reprodukce

Dvacet kontrol skupinové příslušnosti má nulový rozdíl vůči archivům 146, 147, 148, 161 a oběma výchozím soutěžním CSV. Kontrolují se i uložené SHA-256. Základem 107 je odevzdání 59720272 s veřejným skóre 0,61171. Pro 146 používáme soubor ve variantě s opakovanou hustotou. `reproduction.csv` · [Doklad 107](../107_salamander_density_repeats/odevzdani/kaggle_result.json) · `../146_salamander_majority/s_opakovanou_hustotou/manifest.json`

Z kořene projektu se stávajícími obrazovými daty a příznaky z předchozích pokusů lze spustit celý postup na CPU. Výpočet vyžaduje kompilátor g++ s OpenMP.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python experiments/salamander_ordered_spots.py extract
python experiments/salamander_ordered_spots.py matrices
python experiments/salamander_ordered_spot_groups.py learn
python experiments/salamander_ordered_spot_groups.py assess
python experiments/salamander_ordered_spot_audit.py synthetic
python experiments/salamander_ordered_spot_audit.py explain
python experiments/salamander_ordered_spot_audit.py plot
```
