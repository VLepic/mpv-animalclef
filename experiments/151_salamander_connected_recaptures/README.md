# Ochrana opakovaných fotek jednoho mloka při dělení skupin

Tři nově natrénované adaptéry MiewID zachovaly při hlavním prahu **113 ze 116 skutečných párů**, z toho 52 z 55 mezi různými roky. Všechny fotografie zůstaly pohromadě u 36 z 38 odložených jedinců. Pravidlo však ponechalo beze změny i čtyři velké skupiny obsahující různé známé mloky a celou soutěžní skupinu 52 fotografií. Pokus zůstal mimo frontu. `evaluation.csv` · `decision.json`

Z tréninku a kalibrace jsme vyřadili všech 39 identit z cílových skupin a zvlášť odložili další jedince pro měření skutečných opakování. Pro každý adaptér jsme na důsledně oddělené kalibraci určili práh, při kterém ještě existuje cesta mezi fotkami jednoho zvířete. Pár chránila dostatečná podobnost alespoň podle jednoho adaptéru nebo alespoň 24 přímých shod pigmentu. Hlavní práh použil pátý percentil mezi jednotlivci. Druhý percentil zachoval všech 116 párů. Ani jedna z těchto variant ani přísnější desátý percentil nerozdělily soutěžní skupinu. `splits.csv.gz` · `thresholds.csv` · [Protokol](protokol.md)

Přepočet celého soutěžního postupu na všech čtyřech označených sestavách potvrdil, že se přesné členství vybraných skupin zachovalo od prvního hustotního shlukování až po opravy z pokusu 107. Největší obsahovala 43 fotografií od 38 různých mloků. `membership.csv`

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.salamander_connected_training
python -m experiments.salamander_stress_parents
python -m experiments.salamander_connected_recaptures
```
