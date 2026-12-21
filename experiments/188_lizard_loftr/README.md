# LoFTR na narovnaném břiše ještěrky

LoFTR v kombinaci s řídkými obrazovými body přidal na čtyřech odložených sestavách **36 správných párů z 39**. Kontrola se samotnými řídkými body měla 39 správných ze 41. V soutěži kombinace vybrala jen dvojici 15283 a 15422. Její přidání přesně reprodukuje ještěří část dřívějšího odevzdání 58882161. Toto odevzdání tehdy v přímém srovnání s jinak shodnou předpovědí snížilo veřejné skóre o 0,00227. Pokus 188 zůstává bez odevzdání. `evaluation.csv` · `history.csv` · [Dřívější porovnání obou odevzdání](../157_species_mean_ari/README.md)

| Sestava po 274 fotografiích | Správné / přidané páry po kombinaci | Změna ARI proti HSU | Správné / přidané páry samotné řídké kontroly |
|---|---:|---:|---:|
| Kalibrace | 10/10 | +0,15596 | 10/10 |
| Původní holdout | 12/12 | +0,17333 | 13/13 |
| První další populace 130 | 7/7 | +0,10618 | 10/10 |
| Druhá další populace 130 | 6/8 | +0,07443 | 7/9 |
| Nové odchyty 176 s dříve vybranými sousedy | 11/12 | +0,14775 | 9/9 |

Samotný LoFTR ve výběru čtyř nejbližších fotografií zachytil podle sestavy 8 až 11 z 96 pravých párů. Po doplnění řídkého vyhledávání a předchozích návrhů bylo ve výběru 37 až 46 z 96. Samostatný model založený na hustých shodách nenalezl kalibrační práh pro slučování s požadovanou přesností. Všech osm technických kontrol na posunuté a zesvětlené fotce získalo alespoň 291 správně nalezených poloh. `coverage.csv` · `calibration.csv` · `synthetic.json`

Při zpracování obou orientací vstoupilo do verifikace 1 367 soutěžních párů. U vybrané dvojice podpořilo geometrickou transformaci 45 vnitřních obrazových shod z osmi prostorových buněk. U nové dvojice 15209 a 15354, kterou by přidala samotná řídká kontrola, zůstalo 12 shod z pěti buněk a kombinovaná predikce byla pod kalibračním prahem. Celou soutěžní část ještěrek jsme před změnou porovnali s ověřeným 59720272. Označené validační jedince poskytuje jiný druh, ještěrka baleárská. Všechny čtyři hodnocené sestavy jsou podle jedinců oddělené od učení i kalibrace. `previous_proposals.csv` · `decision.json`

Vstupem jsou masky a řídké shody uložené v předchozích pokusech. Při učení kombinace odhadujeme řídké skóre páru zvláštním modelem, ze kterého jsme vynechali oba příslušné jedince. K výběru kandidátů při tréninku sloužily i již naučené řídké shody ze stejné trénovací populace. Prahování celých skupin proběhlo na oddělené populaci. [Protokol a původ modelu](protokol.md) · `weights.json`

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lizard_loftr
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lizard_loftr_eval
```
