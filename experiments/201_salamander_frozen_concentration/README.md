# Co o skupině 52 mloků říkají samotné původní embeddingy?

**Samotný MiewID na maskovaném těle připouští až 47 fotografií téhož mloka, původní MegaDescriptor až 51 z 52.** Podstatně nižší odhad z pokusu 200 tedy závisí na kombinaci obrazových příznaků s učeným modelem. Počet skutečných zvířat v soutěžní skupině zůstává skrytý. `frozen_limits.csv` · [Pokus 200](../200_salamander_identity_concentration/README.md)

Dvě přibližně vyvážené poloviny zahrnují všech 69 známých mloků s alespoň třemi hřbetními fotografiemi. Na každé polovině jsme zvolili práh, který zvládla každá její skutečná trojice, a ověřili jej na druhé polovině. Každý jedinec se do odloženého výsledku započítal jednou. Ve 358 skutečných trojicích bylo 159 pořízeno ve třech různých dnech. Zvířata i snímky v jednotlivých trojicích se uvnitř jedné populace opakují. `animals.csv` · `all_known_triplets.csv`

| Obrazové skóre | Odložení jedinci s porušením ze 69 | Porušené trojice ze 358 | Horní mez fotek jednoho jedince, dvě rozdělení |
|---|---:|---:|---:|
| MiewID na maskovaném těle | 1 | 1 | 47 a 47 |
| Původní MegaDescriptor | 1 | 6 | 51 a 51 |
| Stačí kterýkoli z obou embeddingů | 0 | 0 | 51 a 51 |
| Počet přímých shod pigmentu | 0 | 0 | 51 a 51 |

Při kontrole pigmentu byl nejslabší přijatelný počet lokálních shod v obou polovinách nula. Stejnou podmínku splnila každá soutěžní dvojice. Horní mez 51 vysvětlují dvě přímo ověřené odlišné reference z pokusu 195. Výpočet podporuje používání samostatné validace modelu, který rozlišuje podobné hřbety. `years.csv` · [Předem zapsaný postup](protokol.md) · [Dvě reference](../195_salamander_physical_anchor_splits/README.md)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /opt/venv/bin/python -m experiments.salamander_frozen_concentration
```
