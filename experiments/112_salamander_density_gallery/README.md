# Přiřazení skupin přes známé fotografie stejného mloka

Při požadavku na dva různé referenční snímky, podporu dvou různých náhodných výběrů a alespoň 24 přímých lokálních shod získalo galerijní přiřazení 59 soutěžních fotek. Každá z těchto fotek získala **jinou galerijní identitu**, takže jejich přijetí žádné dvě původní skupiny nespojí. Na označených datech bylo při stejném nastavení správně 17 ze 17 přiřazení v prvním smíšeném panelu, čtyři z pěti v druhém a 17 ze 17 na původním holdoutu. V panelu se všemi referencemi odlišných jedinců se v druhé sadě rovněž objevilo jedno falešné přiřazení. `recognition.csv`

| Pravidlo se dvěma opakováními | První smíšený panel | Druhý smíšený panel | Původní holdout | Nové soutěžní páry |
|---|---:|---:|---:|---:|
| Dvě reference, alespoň 24 shod | 0/0 | 0/0 | 0/0 | 0 |
| Jedna reference, alespoň 24 shod | 2/2 | 3/3 | 0/0 | 0 |
| Dvě reference, samotné přiřazení shlukováním | 4/4 | 0/2 | 0/0 | 2 |
| Jedna reference, samotné přiřazení shlukováním | 4/4 | 0/3 | 0/0 | 3 |

Zlomky zde uvádějí správně přidané vztahy při spojování celých skupin. Při uvolnění požadavku na jednu referenci bez místního obrazového ověření byly všechny tři soutěžní návrhy mezi snímky stejného pohledu. V druhém panelu stejné pravidlo přidalo tři chybné páry a chybovalo i na negativní kontrole, ve které žádný hodnocený jedinec neměl známou referenci. Kandidát pro soutěž z tohoto postupu nevznikl. `added_pairs.csv` · `evaluation.csv`

Pro všech 77 sestav odpovídalo přiřazení dotazovaných fotografií ve všech párových vztazích archivovanému rozšířenému shlukování. Jednotlivý hlas vyžaduje, aby všechny známé reference ve shluku měly jedinou identitu, a podpůrná fotografie musí odpovídat pohledu dotazu. Identita testovaných snímků není při přiřazování k dispozici. `reproduction.csv` · `test_mixed_ballots.csv.gz` · [Předem zapsaný postup](protokol.md) · [Výpočet](../salamander_density_gallery.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_density_gallery
```
