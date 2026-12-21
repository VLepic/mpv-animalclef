# Lokální volba mezi dvěma rysími adaptacemi

Lokální volba mezi maskovaným MiewID 135 a prostorovou kombinací 154 posunula ARI na dvou označených sestavách po 946 fotkách opačným směrem. Na sestavě s omezením počtu fotek na zvíře získala **+0,04578**, na smíšené ztratila **0,01227**. U jedinců mimo původní galerii vyšlo −0,01160. Ze dvou disjunktních populací A/B vyšlo −0,25523 a +0,02294. V soutěži by tento postup přidal čtyři a zrušil 12 087 vztahů proti 135. Do fronty jsme jej nezařadili. `evaluation.csv` · `sensitivity.csv` · `decision.json`

V průměru čtyř samostatných druhových ARI, který používáme po ověření metriky v pokusu 157, činí změny **−0,00307 a +0,01144**. Stejný rozdíl ve směru změn je vidět i při výpočtu jednoho ARI nad všemi fotkami. Ve všech 16 takových kombinacích se smíšeným rysím panelem výsledek klesl o 0,01331 až 0,01855. V dalších 16 se zastropovaným panelem vzrostl o 0,03754 až 0,04167. Každá sestava má 2 409 snímků, sestavy sdílejí snímky a ještěrky zastupuje označený příbuzný druh. `joint_ari.csv` · [Ověření metriky](../157_species_mean_ari/README.md)

Z původních přiřazení jsme vytvořili nejmenší části, na kterých se oba modely shodují. Skupiny těchto částí mohou společně vzniknout jen uvnitř jedné původní skupiny alespoň jednoho modelu. Pořadí slučování a konečný výběr vycházejí z odhadu párových pravděpodobností a očekávaného ARI. Přepočet obou původních predikcí na všech jedenácti sestavách dal shodné párové vztahy. `reproduction.csv` · [Protokol](protokol.md)

Odhad četnosti skutečných párů metodou EM se při změně populace odchyloval. Na vyváženém panelu vyšlo 21,4 % proti skutečným 2,8 %. Citlivá byla i kalibrace na 610 fotkách. Jeden jedinec měl 353 fotografií a při rozdělení podle celých identit obsadil jednu ze tří kontrolních částí sám. Kontrola se samotným MiewID po opravě četnosti zachovala 135 na všech měřených sadách. Simulace se znalostí skutečných štítků našla na smíšené sestavě mezi přípustnými řešeními zlepšení jen +0,002; přiřazení z této simulace slouží pouze k vyhodnocení. `calibration_folds.csv` · `evaluation.csv`

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.lynx_local_consensus
```
