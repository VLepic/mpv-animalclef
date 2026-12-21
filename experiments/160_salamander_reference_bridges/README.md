# Ochrana skutečných dvojic přes referenční fotografie mloků

Přímou podobnost dvou hřbetů jsme doplnili o sílu cesty přes dvě různé referenční fotografie téhož známého mloka. V hlavní variantě se směly oddělit části s jedním nebo dvěma snímky. Na čtyřech dříve vybraných, vzájemně se překrývajících označených skupinách by tento postup správně odstranil **41 ze 41 různých řezaných vztahů**. Všechny pocházely z jediného panelu. Ve dvou kontrolách čistých jedinců zachoval 110/116 a 52/54 skutečných párů. První výsledek těsně minul předem stanovených 95 %. `summary.csv` · `panel_ari.csv` · `thresholds.csv`

V soutěžní skupině by se oddělila jediná fotografie od dalších 51. Při změně okolních fotografií se stejný řez zopakoval na jednom ze tří panelů. Na dalších dvou se mezi společnými fotografiemi nerozdělil žádný pár. Přísnější varianta do soutěže vůbec nezasáhla. Odevzdání jsme nepřidali. `stability.csv` · `decision.json` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_reference_bridges
```
