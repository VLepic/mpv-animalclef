# Ověření připravené želví predikce na devíti sestavách

Sezónní postup zvýšil ARI ve všech devíti sestavách. Mezi 4 335 různými fotografiemi přidal 677 párů. Správných bylo **661 (97,6 %)** u 62 různých želv. Ze 81 celých sloučení bylo 78 úplně správných. V každé sadě přírůstek ARI zůstal kladný i po vynechání všech fotek libovolné jedné želvy, celého fotografického dne nebo po vrácení libovolného jednotlivého sloučení. `evaluation.csv` · `sensitivity.csv` · `merges.csv`

| Sestava | Správné / přidané páry | Změna ARI |
|---|---:|---:|
| Původních pět 500snímkových sestav | 226/235 | +0,00479 až +0,02264 |
| 2015–2016, 500 fotek | 161/161 | +0,03660 |
| 2016–2017, 500 fotek | 154/154 | +0,03448 |
| 35 dalších dnů, 335 fotek | 76/76 | +0,01883 |
| Dalších 87 jedinců vůči předchozí 335snímkové sadě, 500 fotek | 44/51 | +0,01286 |

Na prvních pěti sestavách jsme hodnotili původní model. Na dalších čtyřech jsme hodnotili stejný postup se znovu naučenými sezónními modely a prahy. Pro učení a výběr prahů těchto modelů byly vyloučeny identity příslušné dvojice nových sestav. Stejná želva se mezi různými panely může opakovat. Při kontrole citlivosti znovu skórujeme pevné přiřazení po vynechání fotek. Všechny změny pohromadě obsahovaly 400/401 správných párů z jediného dne, 161/171 mezi dny stejného roku a 100/105 mezi roky. `added_pairs.csv` · [Protokol](protokol.md)

Připravené soutěžní CSV stále spojuje čtyři dvojice skupin a přidává šest párů. Všechny jsou ze stejného dne. Dva případy spojují jednotlivé fotografie a další dva doplňují jednu fotku k dvojici. V měřených sadách bylo přesně se stejnou skladbou dnů a velikostí 14/14 správných sloučení typu 1 + 1 a 5/5 typu 1 + 2. Jde o 19 různých příkladů a 24 vztahů, každý místní příklad se v tomto součtu počítá pouze jednou. Soubor předaný do fronty jsme porovnali po všech želvích řádcích s vyhodnocovanou predikcí a ověřili jeho hash. `test_analogues.csv` · `../75_turtle_unseen_seasons/plan.json`

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_season_audit
```
