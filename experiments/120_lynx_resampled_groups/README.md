# Obměna pětiny snímků při hledání nesourodých rysích skupin

Po deseti obměnách každé sady vzniklo v soutěži 38 možných dělení v 11 velkých skupinách. Nejvyšší skóre společné oběma obrazovým reprezentacím bylo 0,376. Na panelech A a B byla nejvyšší skóre 0,197 a 0,241, žádný práh ze zadaného rozmezí 0,40–0,95 nesplnil podmínky kalibrace. Na soutěži jsme proto plánované skupiny zachovali. `candidates.csv` · `calibration.csv` · `decision.json`

Kontrola se samotným MiewID a pevným prahem 0,60 správně odstranila 56 z 56 vztahů na původním holdoutu a 36 ze 40 na sadě známých jedinců. Na oddělené vývojové sadě třinácti rysů odstranila všech 354 vztahů chybně. Na soutěži se toto pravidlo nespustilo. Ze 81 navržených větví na smíšeném panelu by jedna samostatně odstranila pouze chybné vztahy. Na panelech A a B to bylo po jedné ze 44 a třech ze 45 možností. Výběr těchto správných větví podle skutečných označení slouží jen k vyhodnocení. `evaluation.csv` · `decisions.csv`

Na devíti různých sestavách proběhlo 180 shlukování. Jedno používalo MiewID a druhé LoRA s lokální texturou DINOv3, v obou případech se znovu spočítali sousedé. Každý původní snímek se účastnil osmi běhů na reprezentaci. HDBSCAN na smíšeném panelu zařadilo do skupin v průměru 45 % přítomných původních snímků podle MiewID a 51 % podle LoRA s texturou. Fotky označené za šum neposkytly hlas pro dělení. Pro snímky bez platných tokenů textury se použila podobnost LoRA. `coverage.csv` · `dictionary.npz` · [Protokol](protokol.md) · [Shlukování](../lynx_resampled_groups.py) · [Vyhodnocení](../lynx_resampled_groups_eval.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_resampled_groups
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_resampled_groups_eval
```
