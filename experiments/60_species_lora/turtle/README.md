# 60 – Mořská želva a adaptér LoRA přímo v MegaDescriptoru

Trénink zahrnul 3066 fotografií a 264 identit.
Na 1602 ladicích fotkách byla vybrána epocha 3 ze šesti. Adaptér má 98 304 učených parametrů.

Párové AP na ladění se změnilo z 0.73217 na 0.76867. Prah a váhu podpory galerie vybíráme zvlášť pro každý encoder na stejné sadě. Část ladicích dat se v druhém měření převzorkuje na jedno až čtyři snímky na identitu.

| Varianta | Metoda | ARI na společných 384 | ARI u jedinců mimo galerii | Počet shluků |
|---|---|---:|---:|---:|
| Zmrazený encoder | Samostatné shlukování | 0.86203 | 0.86567 | 94 |
| Zmrazený encoder | Oprava výchozích shluků | 0.76216 | 0.67859 | 63 |
| Archiv | Výchozí obrazová metoda | 0.75985 | 0.67966 | 64 |
| LoRA | Samostatné shlukování | 0.85699 | 0.86931 | 110 |
| LoRA | Oprava výchozích shluků | 0.76292 | 0.67966 | 64 |

Na všech 2748 odložených fotkách vyšlo pro samostatné shlukování následující ARI. Společných 384 snímků je podmnožinou této sady.

- Zmrazený encoder dosáhl 0.78857, na nových jedincích 0.79378.
- LoRA dosáhl 0.79833, na nových jedincích 0.79906.

Číselnými podmínkami výběru prošla oprava výchozích shluků pomocí LoRA.
Konečné rozhodnutí zahrnuje i kontrolu změněných párů a porovnání s druhým obrazovým modelem. [Výběr pro Kaggle](../README.md)

`thresholds.json` · `evaluation.csv` · `common_clusters.csv`

[Protokol experimentu](../protokol.md) · `training.json` · `adapter.pt` · `split.csv` · [Trénovací skript](../../lora_train.py)
