# Rozdělení mločí skupiny podle známých referenčních jedinců

Ve skupině 52 soutěžních snímků prošly oboustrannou kontrolou shody s referencemi tři fotografie. Algoritmus jim přiřadil dvě různá jména. Rozdělení podle těchto jmen oddělilo dvě fotografie od zbývajících padesáti a přerušilo **100 párových vztahů**. Jejich správnost na soutěžních datech neznáme. `group_results.csv` · `removed_pairs.csv.gz`

Ze čtyř plně označených velkých skupin neměla žádná dvě dostatečně doložená jména. V šesti smíšených sestavách byly při plném oddělení dotazu od referencí provedeny řezy, ale žádný přerušený pár neměl oba konce označené. Při pomocné zkoušce, kde bylo možné použít ostatní označené fotografie téhož panelu jako reference, jsme v jedné skupině ověřili osm z 19 přerušených párů. Všech osm bylo odděleno správně. Žádný z nich nespojoval dvě identity vyhrazené pro nezávislou kontrolu. U 38 odložených čistých skupin a dalších devíti skupin z cílové populace se rozdělení nespustilo. Odevzdání jsme vynechali. `decision.json` · `votes.csv.gz`

Každé přidělené jméno vyžadovalo dvě referenční fotografie a kontrolu nejbližšího konkurenčního jedince podle pravidla 81. Řez minimalizoval součet přerušených párových pravděpodobností ze tří modelů 152 a chránil přímo potvrzené shody pigmentu. Na soutěžní skupině dal stejný výsledek i kontrolní řez založený na samotné geometrii. [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_anchored_cut
```
