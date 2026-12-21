# Které původní skupiny zůstanou v rozšířené bance spolu

Mezi 689 soutěžními fotkami nebyly dvě způsobilé skupiny, které by ponechala spojené kompletní banka a aspoň osm z deseti dílčích bank. Požadavek na zařazení **všech fotek obou skupin** se tak na soutěži nespustil ani bez ověřování přímých shod kresby. Samostatné CSV jsme nevytvořili. `candidates.csv` · `evaluation.csv`

| Počet podporujících dílčích bank | Nejméně přímých shod | Správně přidané / všechny různé páry na označených sadách | Přidané páry na soutěži |
|---:|---:|---:|---:|
| 10 | 24 | 9/9 | 0 |
| 8 | 24 | 13/13 | 0 |
| 8 | 12 | 13/19 | 0 |
| 8 | 0 | 14/29 | 0 |

U hranice 24 přímých shod se přínos soustředil na několik místních sad. Na hlavním holdoutu v úplné smíšené bance vzniklo nula párů, na nových smíšených 500snímkových panelech 1/1 a 4/4. Snížení prahu na 12 umožnilo v novém 689snímkovém panelu přidat šest chybných vazeb. Měření zohledňuje všechny páry nově propojených skupin, duplicitní dvojice jsou v souhrnné tabulce započítány jednou. `added_pairs.csv` · [Předem zapsaný postup](protokol.md) · [Implementace](../salamander_density_merges.py)

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.salamander_density_merges
```
