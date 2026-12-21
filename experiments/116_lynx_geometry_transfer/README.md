# Geometrie rysí srsti na dvou sadách oddělených podle jedince

V první sestavě geometrie připojila jednu fotku ke dvěma, ve druhé skupinu dvou fotek ke čtyřem. Všech deset přidaných párů patřilo stejnému rysovi jako jeho protějšek. Každé spojení přineslo celé zlepšení ARI na své sadě. Všech deset dvojic se už podařilo opravit při některém z pěti měření v pokusu 114. Podmínka nového správného vztahu a přínosu pro tři různé rysy tudíž nevyšla. Soutěžní rezervu jsme nevytvořili. `evaluation.csv` · `added_pairs.csv` · `decision.json`

| Sada oproti metodě 84 | Fotky / jedinci | Fotky také v panelu 84 | Správné / přidané páry | ARI před | ARI po |
|---|---:|---:|---:|---:|---:|
| A | 460 / 25 | 426 | 2 / 2 | 0,412708 | 0,412790 |
| B | 460 / 23 | 430 | 8 / 8 | 0,329541 | 0,330130 |

Sady A a B mají navzájem různé identity. Celkem 64 fotografií leželo mimo starší panel 946 snímků. Každá nová sada má přesně 203 levých, 214 pravých, 18 čelních, 18 zadních a 7 neurčených pohledů. Přímé a zrcadlené shody, HDBSCAN, úpravy HSU, HardNet a následná oprava 84 vytvořily nové skupiny pro každou sadu zvlášť. Po opravě 84 se v obou případech znovu našlo totéž geometrické spojení jako před ní. Při vynechání tohoto jediného spojení je zlepšení ARI vždy nula. `inventory.csv` · `sensitivity.csv` · [Výpočet výchozích predikcí](../lynx_geometry_transfer.py)

Osm nejbližších sousedů pro každý ze tří obrazových popisů jsme hledali znovu v rámci každé sady. Vzniklo 6 313 a 5 967 kandidátních dvojic. Při nezměněném prahu a vahách regrese jsme také přesně reprodukovali šest dřívějších soutěžních návrhů z pokusu 114, včetně jejich třinácti párových vztahů. Překryv dřívějších a nových měření omezuje závěr na stabilitu těchto dvou spojení při změně složení sady. [Protokol](protokol.md) · [Párování a vyhodnocení](../lynx_geometry_transfer_eval.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.lynx_geometry_transfer
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_geometry_transfer_eval --pairs
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_geometry_transfer_eval
```
