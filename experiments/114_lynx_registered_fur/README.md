# Geometrická shoda a kresba na vynechané části rysího boku

Geometrický odhad na jedné polovině obrazu a porovnání kresby na opačné polovině proběhly v obou směrech u 425 z 7 565 kalibračních dvojic. Všech 425 dvojic patřilo stejnému rysovi. Podobně šlo na hlavním holdoutu o 59/59 přímých dvojic a na celém 946snímkovém panelu o 198/198. Toto byly většinou fotografie, které už výchozí metoda zařadila společně. U těžších dvojic často geometrie v jedné z polovin chyběla, proto se tento výsledek vztahuje pouze na úzkou část všech kandidátů. `pair_quality.csv`

| Varianta na skutečných skupinách | Kalibrační správné / přidané páry | Hlavní holdout oproti 84 | Smíšený panel oproti 84 | Soutěžní návrh oproti 84 |
|---|---:|---:|---:|---:|
| Regrese na tělových podobnostech | 30/30 | 0/0 | 12/12 | 20 párů |
| Navíc geometrie přímých bodů | 23/23 | 0/0 | 25/25 | 13 párů |
| Navíc ověření obou vynechaných polovin | žádný způsobilý práh | 0/0 | 0/0 | 0 párů |

Poslední varianta při kalibraci nabídla dvě skupinová spojení s pěti správnými vztahy. Nedoložila nové spojení pro požadované tři různé jedince. Fyzicky ověřené přímé shody tak v soutěžním souboru neuplatňujeme. Samotná geometrická kontrola přidala napříč odloženými sadami 27 různých vztahů, každý správný, u pěti rysů. Na hlavním holdoutu i doplňkové sadě měla nulový zásah. Tuto kontrolu jsme neodeslali. `calibration.csv` · `evaluation.csv` · `added_pairs.csv`

Na 46 884 různých dvojicích jsme porovnali RootSIFT s místně zesíleným kontrastem, poměrový test v obou směrech a podobnostní transformaci s RANSAC. Každý snímek navrhlo až osm sousedů ze stejného boku z každé ze tří reprezentací. Slovník lokálních příznaků i párové regrese se učily na 15 známých trénovacích jedincích. Prahy pocházejí od jiných 13 rysů. Počítáme minimální výsledek mezi oběma směry prostorového ověření. Jestliže v některé předepsané části chybí geometrie či dostatečně kontrastní překryv, její korelace je nedostupná. Při prvním výpočtu OpenCV odmítlo souřadnice mapování s přesností float64. Po opravě na float32 byl výpočet dvojic zopakován. V kontrole se známým natočením o 8 stupňů a posunem vyšel v 57 použitelných částech trénovacích snímků medián správně zarovnané korelace 0,933. Po posunutí samotné textury činil 0,005. `synthetic_alignment.csv` · [Předem zapsaný postup](protokol.md) · [Výpočet obrazových shod](../lynx_registered_fur.py) · [Vyhodnocení](../lynx_registered_fur_eval.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_registered_fur
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_registered_fur_eval
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_registered_fur --check-alignment
```
