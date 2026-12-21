# Sloučení želv vyfotografovaných v jediném dni

Před sezónním krokem 75 přidala podobnost těla na obou nových sadách šest ze šesti a čtyři ze čtyř správných párů. Každý výsledek pocházel z jediného sloučení a pomohl jediné želvě. Po kroku 75 už pravidlo ani na jedné nové sadě nic nespojilo. V soutěži by přesto přidalo 36 párů v osmi sloučeních. Pro další odevzdání jsme tento zásah nevybrali. `evaluation.csv` · `sensitivity.csv` · `decision.json`

| Sada | Před krokem 75, správné / přidané | Po kroku 75, správné / přidané |
|---|---:|---:|
| Sedm dříve prozkoumaných panelů, 3 500 různých snímků | 258/258 | 150/150 |
| 335 nových fotek z dosud nepoužitých dnů | 6/6 | 0/0 |
| 500 nových fotek dalších jedinců | 4/4 | 0/0 |
| Soutěž, počet navržených párů | 41 | 36 |

První sada obsahuje všech 335 způsobilých fotek 34 jedinců z 35 dnů z let 2010–2018. Druhá obsahuje 500 fotek 87 jiných jedinců z 36 jiných dnů z let 2011–2021. Její denní četnosti se od soutěže liší přemístěním jediného snímku. Obě sady jsou navzájem oddělené fotografiemi, identitami i dny. Při srovnání s dřívějším průzkumem z 122 a 124 se na jiných fotkách opakuje 24 a 71 jedinců. První panel nesdílí s průzkumem žádné datum, druhý sdílí všech 36. U nových sezónních modelů jsme pro učení a výběr prahů použili 217 želv mimo 121 hodnocených. `photos.csv` · `daily_profile.csv` · `season_development.csv`

Pravidlo vychází z dodatečného zjištění v pokusu 124. Ve starších panelech jsme nejprve viděli 273/275 správných jednotlivých párů vyfotografovaných ve stejný den. Do nového pravidla projde celé sloučení až tehdy, když každá fotografie obou skupin pochází z téhož dne. Ponechali jsme původní práh i výběr vzájemně prvních skupin. Výpočet na dřívějších panelech reprodukoval přesně stejné dvojice jako filtrování archivovaných změn 124. Pro návrh na odevzdání jsme požadovali i na čerstvých sadách přínos více zvířatům, nezávislý na jediném sloučení. Největší soutěžní zásah by přidal osm vztahů, největší nově ověřený jich přidal šest před krokem 75. [Předem zapsané podmínky](protokol.md) · `proposals.csv.gz` · `added_pairs.csv`

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_day_panels
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_same_day_body
```
