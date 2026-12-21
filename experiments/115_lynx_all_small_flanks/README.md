# Úplné porovnání malých skupin stejného boku

Na všech předepsaných sadách a obou výchozích predikcích bylo potřeba porovnat 55 004 různých dvojic, z nichž 7 198 už mělo měření z pokusu 114. **Ani jedno ze 47 806 doplněných porovnání** neuspělo v geometrickém ověření obou prostorových polovin v obou směrech. Na soutěži jsme u plánované rysí predikce porovnali 16 482 dvojic včetně vazeb uvnitř skupin. Z toho bylo 14 833 mimo původní výběr nejbližších sousedů. Všech 19 soutěžních párů se shodou v obou polovinách už bylo v dřívějším výběru. `coverage.csv` · `test_planned_pairs.csv.gz`

V kalibraci mělo při nezáporné korelaci a nezáporném náskoku nad posunutým vzorem správnou přímou shodu 72 z 72 dvojic čtyř různých rysů. Po omezení na malé skupiny a kontrole jejich vnitřních shod tento práh nepřidal žádný nový vztah. Žádný z 18 předem zadaných prahů neprošel skupinovou kalibrací. Soutěžní CSV z tohoto pokusu nevzniklo. `calibration.csv` · `evaluation.csv`

V levém a pravém pohledu jsme porovnali každou přípustnou dvojici skupin o jedné až pěti fotkách a se součinem velikostí nejvýše 12. Přípustná je také každá vnitřní dvojice takové skupiny pro ověření souvislosti kresby. Kalibrace pracuje s úplnými výsledky a první sadou přímých dvojic ze 114. Část fotografií i měření byla tedy známá už při návrhu pokusu. [Předem zapsaný postup](protokol.md) · [Všechna párování](../lynx_exhaustive_flanks.py) · [Vyhodnocení](../lynx_exhaustive_flanks_eval.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_exhaustive_flanks
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_exhaustive_flanks_eval
```
