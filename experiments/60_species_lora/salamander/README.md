# 60 – Mlok a adaptér LoRA přímo v MegaDescriptoru

Trénink zahrnul 560 fotografií a 353 identit.
Na 355 ladicích fotkách byla vybrána epocha 6 ze šesti. Adaptér má 98 304 učených parametrů.

Párové AP na ladění se změnilo z 0.07650 na 0.12764. Prah a váhu podpory galerie vybíráme zvlášť pro každý encoder na stejné sadě. Část ladicích dat se v druhém měření převzorkuje na jedno až čtyři snímky na identitu.

| Varianta | Metoda | ARI na společných 384 | ARI u jedinců mimo galerii | Počet shluků |
|---|---|---:|---:|---:|
| Zmrazený encoder | Samostatné shlukování | 0.08510 | 0.09278 | 319 |
| Zmrazený encoder | Oprava výchozích shluků | 0.44244 | 0.50695 | 230 |
| Archiv | Výchozí obrazová metoda | 0.46382 | 0.53084 | 228 |
| LoRA | Samostatné shlukování | 0.10575 | 0.11056 | 333 |
| LoRA | Oprava výchozích shluků | 0.45576 | 0.52072 | 231 |

Na všech 390 odložených fotkách vyšlo pro samostatné shlukování následující ARI. Společných 384 snímků je podmnožinou této sady.

- Zmrazený encoder dosáhl 0.08499, na nových jedincích 0.09260.
- LoRA dosáhl 0.10555, na nových jedincích 0.11032.

Žádná z těchto variant nesplnila číselné podmínky výběru.
Konečné rozhodnutí zahrnuje i kontrolu změněných párů a porovnání s druhým obrazovým modelem. [Výběr pro Kaggle](../README.md)

`thresholds.json` · `evaluation.csv` · `common_clusters.csv`

[Protokol experimentu](../protokol.md) · `training.json` · `adapter.pt` · `split.csv` · [Trénovací skript](../../lora_train.py)
