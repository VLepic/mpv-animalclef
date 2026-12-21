# Přenos maskovaného MiewID na jiné zastoupení rysů

Při novém výběru 946 fotografií s omezením počtu snímků jednoho rysa vzrostlo ARI z **0,28311 na 0,29660**. Na 519 snímcích při nejvýše dvaceti fotkách každé identity vzrostlo z **0,03741 na 0,10873**. Původní obrazové shluky i jejich přeskupení jsme počítali od začátku samostatně pro každý výběr. Použili jsme zafixovaný adaptér, párovou regresi a práh 0,30 z měření 135. `evaluation.csv` · [Protokol](protokol.md) · `decision.json`

| Sestava | Fotky / jedinci | Nejvíc fotek jedné identity | Nové fotky proti původnímu panelu 946 | Změna rysího ARI | Podíl příznivých obměn |
|---|---:|---:|---:|---:|---:|
| Plná s omezením | 946 / 49 | 115 | 145 | +0,01349 | 388/400 |
| Rovnoměrnější | 519 / 49 | 20 | 63 | +0,07132 | 400/400 |

Zdrojových 1 122 fotografií pochází od jedinců mimo vývojovou a kalibrační sadu. Žádná z těchto konkrétních fotografií nebyla v dřívější galerii MiewID, jiné snímky některých jedinců v ní byly. Panely sdílejí jedince i část snímků navzájem a s původním vyhodnocením. V každém panelu vznikla nová predikce HSU, včetně SIFT, LightGlue, HardNet a následného připojení podle pravidla 84. Ve 400 obměnách jsme potom náhodně ponechali 70 % různých jedinců a hodnotili už pevné přiřazení snímků. Medián změny byl +0,05162 a +0,09320. Na původní 946snímkové sestavě bylo příznivých 367 ze 400 obměn. `panels.csv` · `inventory.csv` · `sensitivity.csv`

Na novém panelu 946 bylo z 38 514 přidaných párů správných 7 464 a z 1 488 odstraněných bylo 1 442 skutečně chybných. Na rovnoměrnější sadě model správně odstranil 17 873 vztahů ze 17 907. U druhé sady mělo přeskupení podle samotného výřezu o 0,00377 vyšší ARI než celá adaptovaná varianta. Původní metodu 135 vybíráme jako jediný společný kandidát pro všechny soutěžní rysy. `full_capped_predictions.csv` · `balanced_predictions.csv`

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_population_transfer
```
