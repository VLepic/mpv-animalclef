# Konsenzus opakovaných výběrů rysích fotografií

Čtyřicet výběrů s osmdesáti procenty snímků a následná většina dala na původním panelu 946 fotek o **0,00145 nižší** druhové ARI než 135. Na stejně velké sadě se zastropováním fotek na zvíře vyšlo **+0,01244**. U samostatného panelu rysů mimo galerii vyšlo −0,00393. Kontrola se stejnými párovými pravděpodobnostmi při všech výběrech měla na dvou úplných sadách rovněž opačná znaménka. `evaluation.csv` · `decision.json`

Při společném shlukování se skutečnými soutěžními fotkami činily přírůstky u populace A +0,00636 a +0,03036 a u populace B −0,00945 a +0,00520. Rozdíly jsou proti 135 na stejných 460 označených snímcích každé populace. Hlavní varianta by v soutěži přidala 532 a odstranila 2 090 párů. Každá dvojice hlasovala v 24 až 32 opakováních. Dvě nezávislé poloviny opakování vybraly zásahy s Jaccardovým indexem 0,835. Výsledky nepodpořily další odevzdání. `mixed_evaluation.csv` · `competition_votes.npz` · `stability.csv`

Ve všech výběrech se použilo hotové vstupní přiřazení 84. Většinová varianta vždy znovu spočítala obrazovou hustotu i hierarchii na dostupných fotografiích. Rychlý výpočet dal na celých panelech i na vybraném kontrolním výřezu každého panelu stejná párová rozhodnutí jako přímá regrese. `reproduction.csv` · `mixed_reproduction.csv` · [Protokol](protokol.md)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.lynx_subsample_consensus
python -m experiments.lynx_subsample_consensus --mixed
```
