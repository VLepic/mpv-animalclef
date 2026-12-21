# Která želví spojení přes rok lze rozdělit?

Kontrolovali jsme pouze skupiny zasahující do dvou kalendářních let. Nejjednodušší pravidlo je rozdělilo, když před opravou tělovou LoRA nespojoval obě části žádný pár už po druhém průchodu HardNetu. Na řidším panelu tak odpadlo 14 chybných i deset správných vztahů a ARI kleslo o 0,00065. Na výběru po fotografických dnech odpadlo všech devět chybně spojených vztahů, které pravidlo označilo. `evaluation.csv`

Při dodatečném požadavku, aby spojení obou částí odmítlo i samostatné obrazové a sezónní shlukování, nastaly změny na dvou označených panelech. V každém šlo o dvě skupiny.

| Výběr | Správně odstraněné chybné páry | Chybně odstraněné správné páry | Změna ARI |
|---|---:|---:|---:|
| 2021–2022 | 4 | 0 | +0,00042 |
| Podle fotografických dnů (95) | 4 | 0 | +0,00110 |
| 2019–2020, řidší panel a společný holdout | 0 | 0 | 0 |

Na soutěži by toto pravidlo vyřadilo 28 vztahů v pěti skupinách. Z toho 20 připadá na jediné spojení pěti fotek s dalšími čtyřmi. Ve všech čtyřech označených zásazích šlo jen o jednu fotku proti jedné až třem. Varianta vyžadující, aby pro obě roční části existovala lépe odpovídající jiná skupina podle obou embeddingů, nezasáhla nikde. Celé pravidlo s 28 změnami zůstává místní. Užší variantu ověřuje pokus 97 na dalších fotografiích. `decisions.csv` · [Protokol](protokol.md) · [Výpočet](../turtle_cross_year_split.py)
