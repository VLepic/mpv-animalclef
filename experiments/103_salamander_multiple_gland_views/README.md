# Potvrdí spojení žlázy i druhá fotografie?

Na původním holdoutu dvě přímá porovnání nad dřívějším obrazovým prahem podpořila šest správných vztahů, na celých 718 fotkách šest proti HDBSCAN a 28 proti galerijním skupinám. Všechny tyto vztahy byly správné. Při novém trénování na samostatných identitách se výsledky lišily podle toho, jak jsme zvolili práh. `evaluation.csv` · `selected_groups.csv`

| Hodnoticí sada | Správné / všechny přidané páry při původním obrazovém prahu | Správné / všechny při kalibraci na celých skupinách |
|---|---:|---:|
| Původní holdout, 384 fotek | 6/6 | 0/0 |
| Dalších 334 fotek, galerijní základ | 18/18 | 0/0 |
| Všech 718 fotek, galerijní základ | 28/28 | 0/0 |
| První samostatná polovina, 694 fotek | 0/0 | 6/9 |
| Druhá samostatná polovina, 694 fotek | 10/10 | 0/0 |

V kalibraci jsme vytvořili skupiny pouze ze stejného pohledu a lokálních shod skvrn. Na původních vývojových identitách našel vyhledávač 934 dvojic skupin se dvěma možnými potvrzeními, 12 dvojic zahrnovalo nějaký skutečný vztah. Žádný práh nesplnil podmínku 95 % nových párů správně a alespoň tří správně zasažených zvířat. V první oddělené vývojové polovině byla situace obdobná. Ve druhé sedm přijatých skupinových spojení na kalibraci přidalo 27/27 správných vztahů. Na opačné hodnoticí polovině přenesl stejný práh šest správných i tři chybné vztahy. `calibration.csv` · `proposals.csv.gz`

Stejné dvě soutěžní skupiny po pěti fotkách vybraly oba nezávislé vývojové výběry, každý však při jiném způsobu nastavení prahu. Shodu lze podložit dvěma fotografiemi z různých dnů alespoň na jedné straně. Na celém označeném souboru měly nejméně pět hřbetních a pět pravostranných fotografií jen dvě identity. V kalibračních a hodnoticích návrzích bylo 26 záznamů s takto velkými oběma skupinami. Žádný z nich nespojoval dvě skupiny sdílející skutečnou identitu. Některé fotografie a návrhy se opakují. Zisk z přidání 25 soutěžních vztahů tak nemá obdobný příklad na přirozeně vzniklých označených skupinách a žádná varianta nesplnila podmínky na třech hlavních sadách. `added_pairs.csv.gz` · [Protokol](protokol.md) · [Výpočet](../salamander_multiple_gland_views.py)
