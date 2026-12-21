# Referenční fotografie jako součást rysího shlukování

Při společném shlukování soutěžních a referenčních fotek přinesly nejvýše dvě reference na každý bok na dvou úplných označených panelech po 946 snímcích **+0,00035 a +0,01169** druhového ARI vůči 135. Na samostatném panelu jedinců mimo původní galerii však vyšlo **−0,01183**. Na čtyřech smíšených sestavách se skutečnými soutěžními fotkami vyšly u první populace −0,00316 a +0,01784, u druhé −0,00602 a −0,00244. Výsledky nepodpořily další odevzdání. `evaluation.csv` · `decision.json`

Soutěžní výpočet používá 155 referencí od 47 rysů, z toho 83 prvních a 72 druhých fotografií v příslušném výběru podle boku. Po jejich odebrání z výsledku by mezi soutěžními fotkami přibylo 1 775 a ubylo 1 125 vztahů. Kontrola se samostatným skupinovým kódem pro každou referenční fotografii získala na dvou úplných označených sadách 0,01995 a 0,01474, ale ve dvou okolích druhé populace měla změny −0,02078 a −0,00294. Při použití referencí pouze pro odhad lokální hustoty bylo změn soutěžní predikce méně. `references.csv.gz` · `leave_one_out.csv`

Pro každý panel se reference vybírají až po vyřazení jeho fotografií. Simulace se skrytím všech hodnocených jmen probíhá jen u plně označených panelů. Kontrolní přepočet původní metody měl nulové párové rozdíly na všech patnácti panelech. `reproduction.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.lynx_gallery_anchors
```
