# Přeřazení rysích shod podle společných sousedů

Po zapojení společných sousedů se na dvou úplných výběrech po 946 fotografiích druhové ARI změnilo o **−0,00993 a +0,00297** vůči modelu 135. Na odložené populaci A kleslo o 0,25987. Pro Kaggle zůstává připravený původní model 135. `evaluation.csv` · `decision.json`

Na pěti kalibračních sestavách vyhrála váha sousedů 0,25 a práh 0,23. Úplné ARI při kalibraci získalo v průměru 0,00787, po zastropování na 20 fotografií na jedince 0,01172. U samotného původního skóre vyšel znovu práh 0,30. Celé původní rozdělení jsme reprodukovali na všech 19 sestavách. `settings.csv` · `reproduction.csv`

| Odložené hodnocení | Změna druhového ARI po zprůměrování okolí |
|---|---:|
| První úplná sestava, 946 fotek | −0,00993 |
| Druhá úplná sestava, 946 fotek | +0,00297 |
| Jedinci mimo dosavadní galerii | +0,00797 |
| Populace A a B samostatně | −0,25987 a +0,03057 |
| Populace A ve dvou prostředích se soutěžními fotkami | −0,01485 a +0,00280 |
| Populace B ve dvou prostředích se soutěžními fotkami | −0,01118 a +0,00345 |

Na první úplné sestavě bylo správných 952 z 5 750 přidaných párů. Ze 1 044 rozdělených párů patřilo 629 stejnému rysovi. V soutěži by metoda přidala 3 399 vztahů, 1 555 odstranila a počet skupin snížila ze 64 na 54. Kontrola bez průměrování okolí získala na obou úplných výběrech, ale ztratila u rysů mimo galerii a na samostatné populaci A. Čtyři směsi hodnotí pouze označené fotografie. `test_predictions.csv` · [Protokol a odkaz na metodu](protokol.md) · [Výpočet](../lynx_reciprocal_miew.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_reciprocal_miew
```
