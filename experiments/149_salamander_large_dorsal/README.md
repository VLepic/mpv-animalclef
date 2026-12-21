# Ověření velké hřbetní skupiny mloků podle těla a pigmentu

Ve velké soutěžní skupině by tři obrazové modely a přímá shoda pigmentu ponechaly 33 skupin. Rozdělilo by se **1 289 z 1 326 párů**. Předem určená zátěžová kontrola rozdělení nepřijala. Její nejvyšší odhad připustil až 933 pravých vztahů při přípustné mezi 322. U dvou tréninků chybělo mezi obdobími dost pravých případů pro odhad; konzervativní výpočet proto připočetl všech 387 dotčených vztahů. Veřejné odevzdání z tohoto experimentu nevzniklo. `groups.csv` · `strata.csv` · [Pravidla](protokol.md)

V přirozeně vzniklých velkých skupinách z označených a smíšených sad by samotné obrazové rozdělení správně zrušilo všech **640 různých navržených označených párů**. V hodnocených skupinách bylo 17 různých pravých párů a všechny by zůstaly spojené. Při kontrole pouze na skutečných jednotlivých zvířatech se třemi a více hřbetními fotosnímky by stejná obrazová metoda přerušila 142 ze 462 výskytů pravých vztahů. Ani jednu z těchto 78 čistých skupin nepřijala zátěžová kontrola k rozdělení. Sady se překrývají. `labelled_pairs.csv.gz` · `pure_controls.csv` · `detectors.csv`

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_large_dorsal
```
