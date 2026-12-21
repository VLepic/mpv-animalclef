# Mločí LoRA pro opakované snímky stejného pohledu

Na dvou identitně oddělených 689snímkových panelech vzrostlo ARI proti hustotnímu základu s opravami 109 o **0,10480 a 0,02519**. Na 384 původních odložených fotografiích, kde máme kompletní soutěžní postup včetně plánovaných úprav 107, však kleslo **z 0,48479 na 0,47866**. U jeho podmnožiny mimo původní galerii činila ztráta 0,04802. Úplné přeskupení do fronty nezařazujeme. `evaluation.csv` · `decision.json`

| Odložená sada | Výchozí ARI | Skvrny | Skvrny a maskované tělo | Včetně LoRA |
|---|---:|---:|---:|---:|
| První, 689 fotek | 0,34864 | 0,45339 | 0,43975 | 0,45344 |
| Druhá, 689 fotek | 0,44425 | 0,45211 | 0,46032 | 0,46943 |
| Původní holdout, 384 fotek | 0,48479 | 0,45260 | 0,47995 | 0,47866 |

U každého ze tří rozdělení jsme na maskovaných snímcích samostatně natrénovali adaptér v poslední konvoluci MiewID. Všech 96 dávek střídá hřbetní a pravostranné pohledy. Každý pozitivní pár tvoří jiné fotografie stejného jedince ze stejné orientace, pokud možno z různých dnů. Párovou regresi učíme samostatně pro každý pohled a mezi skupinami používáme průměrnou vazbu. Potom obnovíme dřívější páry mezi různými pohledy. Kalibrace na vlastních identitách vybrala úplné přeskupení u všech variant se skvrnami. [Protokol](protokol.md) · `rules.json` · `retrieval.csv`

Na původním holdoutu adaptér zvýšil AP hřbetních párů proti stejné kombinaci bez adaptéru z 0,753 na 0,772, u pravého boku z 0,574 na 0,583. Při celém přeskupení správně přidal 20 ze 34 vztahů a mezi 149 odstraněnými bylo 99 původně chybných. Izolovaná varianta pouze pro sloučení přidala 26 správných vztahů ze 75. V soutěži by se mezi třemi samostatnými modely se zahrnutým dělením rušilo 1 527 až 1 563 vztahů. Menší zásah s potvrzením všech členů skupiny hodnotíme v pokusu 141. `all_modes.csv` · [Další ověření](../141_salamander_confirmed_groups/protokol.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.salamander_same_view
python -m experiments.salamander_same_partition
```
