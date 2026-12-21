# Opatrné rozpojení mločích skupin při shodě tří popisů

Na odloženém 689snímkovém panelu bylo správné odstranění **181 z 202 párů**. ARI celého panelu vzrostlo o **0,03492**, u jedinců mimo galerii kleslo o **0,00251**. Na dvou dalších rozděleních kalibrace podmínky nesplnila. Žádný soutěžní řez nezískal podporu všech tří tréninků. Sestavu jsme ponechali mimo frontu. `evaluation.csv` · `decision.json`

| Učicí rozdělení | Nejvyšší přesnost v kalibraci při zásahu ve třech nebo více skupinách | Odložený výsledek po výběru prahu |
|---|---:|---|
| První | 75/77 (97,4 %) | Na druhém panelu se rozdělilo 51 skupin. Zrušilo se také 21 skutečných párů. |
| Druhé | 61/65 (93,8 %) | Původní skupiny |
| Původní | 30/32 (93,8 %) | Původní skupiny |

V každé skupině jsme spojili fotky, které některý ze tří modelů ponechal spolu nebo které chránila přímá shoda pigmentu či registrace masky. Zvolený první model by sám zasáhl 58 soutěžních skupin. Na jeho odloženém panelu dal požadavek shody tří modelů stejné řezy jako samotný adaptér. Všechna nastavení používají skupiny podle stejného pohledu a hodnotí změny proti úplnému postupu 142. `calibration.csv` · `removed_pairs.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_agreed_splits
```
