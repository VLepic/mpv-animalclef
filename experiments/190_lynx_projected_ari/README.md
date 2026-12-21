# Přenos místní přesnosti na skutečnou skladbu rysích skupin

Převážení kalibračních párů podle velikostí skupin přecenilo přínos úplného rysího přeskupení 135. Na dvou odložených sestavách předpovědělo zvýšení druhového ARI o **0,38249 a 0,34556**, skutečné zvýšení činilo **0,00959 a 0,01337** vůči původním skupinám před 84. Pro soutěž metoda rovněž předpovídala růst. Veřejné skóre po skutečném odevzdání 135 kleslo o 0,00390 při změně jediného druhu. Veřejné skóre hodnotí část soutěže. Odhad z experimentu proto nepoužíváme jako podklad pro další odevzdání. `projection.csv` · [Potvrzené odevzdání 135](../135_lynx_masked_miew/odevzdani/kaggle_result.json)

Stejný výpočet u malých sloučení 185 odhadl na obou úplných sadách +0,00048 a +0,00069. Naměřili jsme +0,00118 a +0,00168. Na devíti označených sestavách byla průměrná absolutní chyba odhadu přírůstku pro 185 přibližně 0,00067, u 135 pak 0,18908 druhového ARI. Podle složení konkrétních 59 soutěžních vztahů z 185 projekce vyšla +0,00066. U 14 vztahů nepokrývala jejich přesnou kombinaci znaků žádná kalibrační dvojice, u všech 59 byla váha odpovídajících příkladů menší než 20. Po vyřazení kteréhokoli kalibračního rysa se odhad měnil od +0,00055 do +0,00079. Tento rozsah postihuje jen změny uvnitř jedné kalibrační populace. `calibration_support.csv` · `sensitivity.csv`

Odhad vychází ze 185 745 různých párů 13 kalibračních rysů. Kromě pravděpodobnosti MiewID využívá čtyři shody či neshody o členství v předpovězených skupinách a velikosti skupin. Málo obsazené kombinace postupně přecházejí na obecnější kalibrační četnosti. U všech devíti označených sestav a čtyř modelů jsme s pravými vztahy ověřili přesnou shodu přepočtu se scikit-learn. U všech tří dosud odevzdaných rysích rozdělení jsme ověřili stejné párové vztahy na 946 soutěžních snímcích. Rozdíly při aplikaci metody 135 a malé 185 na soutěži odpovídají 22 352 a 59 párům proti aktuálnímu vítěznému základu. `source.json` · [Předem stanovený postup](protokol.md)

Označíme-li celkový počet dvojic jako M, počet pravých spojení jako R, počet předpovězených spojení jako P a velikost jejich průniku jako T, pak platí `ARI = (T − RP/M) / ((R + P)/2 − RP/M)`. Na neoznačeném panelu dosazujeme do R a T součty odhadnutých pravděpodobností. Na přesnost tohoto přiblížení má vliv především přenos předpokládané četnosti pravých spojení.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_projected_ari
```
