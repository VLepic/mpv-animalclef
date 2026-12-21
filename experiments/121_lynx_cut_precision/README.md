# Odhad přesnosti dělení podle párů v jiných skupinách

Model naučený na panelu B vybral při kalibraci práh 0,75. Na jeho vlastních skupinách při predikci s vynecháním hodnocené skupiny správně odstranil 296 z 347 vztahů. Na panelu A s jinými jedinci následně odstranil správně pouze 72 z 312. Rysí ARI kleslo o 0,00837. Při učení na A chyběl práh s dostatečným přínosem ve dvou skupinách. V soutěži hlavní metoda žádné dělení nevybrala. `calibration.csv` · `thresholds.json` · `evaluation.csv`

| Model s pevným prahem 0,80 | Učení → hodnocení | Správně odstraněné / odstraněné | Změna ARI |
|---|---|---:|---:|
| Vzhled těla | A → B | 198 / 249 | +0,00096 |
| Vzhled těla | B → A | 1 023 / 1 056 | +0,02119 |
| Vzhled těla a hlasy z obměn sady | A → B | 198 / 249 | +0,00096 |
| Vzhled těla a hlasy z obměn sady | B → A | 72 / 312 | −0,00837 |

Průměrná párová přesnost (AP) při hodnocení na jiných jedincích u tělové kontroly vyšla 0,718 na B a 0,918 na A. Přidání hlasů z obměn fotek dalo 0,671 a 0,917. Podobné pořadí mnoha párů může vést k rozdílným zásahům u jedné celé skupiny. Při požadavku na shodu obou tělových modelů při pevném prahu 0,80 bylo správných 348 z 368 odstraněných párů na sestavě 946 snímků a 30 ze 174 na samostatně shlukovaných jedincích mimo původní galerii. Na soutěži se oba modely neshodly na žádném takovém dělení. `pair_quality.csv` · `scores.csv.gz` · `decisions.csv`

Oba hlavní přenosy používají navzájem různé jedince i fotografie. Každá velká výchozí skupina přispívala k regresi stejnou souhrnnou vahou 100. V omezené kalibraci uvnitř učící sady vynecháváme celou skupinu, týž rys se může objevit i v jiné skupině téhož panelu. Ve smíšené sadě a jejích odvozených sestavách se identity s oběma učícími sadami překrývají, proto jejich společné výsledky nejsou další nezávislou validací. Na oddělené sadě 610 fotografií třinácti jiných identit konsenzus při prahu 0,80 ani při kalibrovaném prahu nezasáhl. [Protokol](protokol.md) · [Výpočet](../lynx_cut_precision.py) · `decision.json`

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_cut_precision
```
