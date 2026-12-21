# 60 – Rys a adaptér LoRA přímo v MegaDescriptoru

Trénink zahrnul 1256 fotografií a 47 identit.
Na 417 ladicích fotkách byla vybrána epocha 5 ze šesti. Adaptér má 98 304 učených parametrů.

Párové AP na ladění se změnilo z 0.20268 na 0.25692. Prah a váhu podpory galerie vybíráme zvlášť pro každý encoder na stejné sadě. Část ladicích dat se v druhém měření převzorkuje na jedno až čtyři snímky na identitu.

| Varianta | Metoda | ARI na společných 384 | ARI u jedinců mimo galerii | Počet shluků |
|---|---|---:|---:|---:|
| Zmrazený encoder | Samostatné shlukování | 0.15602 | 0.01374 | 98 |
| Zmrazený encoder | Oprava výchozích shluků | 0.37264 | 0.05049 | 161 |
| Archiv | Výchozí obrazová metoda | 0.37264 | 0.05049 | 161 |
| LoRA | Samostatné shlukování | 0.25995 | 0.01331 | 53 |
| LoRA | Oprava výchozích shluků | 0.37265 | 0.05049 | 159 |
| Dotrénované poslední dva bloky | Samostatné shlukování | 0.12322 | 0.00265 | 158 |
| Dotrénované poslední dva bloky | Oprava výchozích shluků | 0.37076 | 0.05049 | 160 |

Na všech 1058 odložených fotkách vyšlo pro samostatné shlukování následující ARI. Společných 384 snímků je podmnožinou této sady.

- Zmrazený encoder dosáhl 0.12758, na nových jedincích 0.12074.
- LoRA dosáhl 0.21263, na nových jedincích 0.23937.
- Dotrénované poslední dva bloky dosáhl 0.11739, na nových jedincích 0.07277.

Číselnými podmínkami výběru prošla oprava výchozích shluků pomocí LoRA.
Konečné rozhodnutí zahrnuje i kontrolu změněných párů a porovnání s druhým obrazovým modelem. [Výběr pro Kaggle](../README.md)

`thresholds.json` · `evaluation.csv` · `common_clusters.csv`

[Protokol experimentu](../protokol.md) · `training.json` · `adapter.pt` · `split.csv` · [Trénovací skript](../../lora_train.py)
