# Ověření nových mločích spojení na každé fotografii obou skupin

Požadavek shody všech členů skupiny ve třech variantách shlukování 140 ponechal na 689snímkových panelech 6 a 13 možných spojení. Po doplnění pigmentové a geometrické kontroly zbylo po jednom vzájemně prvním návrhu. Vytvořily by **8/8 a 4/4 správných párů**. Na původním kompletním holdoutu neprošlo geometrickým ověřením žádné spojení. Na třech kalibracích chybělo potvrzení u dvou různých jedinců, takže jsme pravidlu nenastavili práh. `groups.csv` · `evaluation.csv` · `decision.json`

Tři naučené verze navrhly na soutěžních fotografiích před ověřením tři, jedno a jedno spojení celých skupin. Ani jeden z těchto návrhů neměl pro každého člena protějšek s kladnou geometrickou podporou. Základem byla plánovaná predikce 107. Další CSV jsme neodeslali. `rules.json` · [Předem napsaný protokol](protokol.md)

Při porovnání dvou skupin registrujeme dvojice téhož pohledu podle obrysu a lokálních shod SIFT na těle. Skóre obsahuje překryv žlutého pigmentu, překryv masky a počet geometricky potvrzených shod. U každé fotky hledáme nejlepší protějšek a z obou skupin vezmeme nejslabší takové potvrzení. Další kontrola používá přímé shody pigmentu na stejných kandidátech. Jejich kalibrace rovněž neposkytla pravidlo pro odevzdání. [Implementace](../salamander_confirmed_groups.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.salamander_confirmed_groups
```
