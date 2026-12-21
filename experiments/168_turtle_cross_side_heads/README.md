# Želví hlavová LoRA pro pohled z druhé strany

Při pevném nulovém prahu vytvořilo sloučení podle těla, dvou hlavových vektorů a obrazového odhadu směru **1 565 správných z 1 585 nově spojených párů** na pěti hlavních 500snímkových panelech. Šlo o třicet různých správně spojených želv. Na každém z pěti panelů vzrostlo ARI proti plánované metodě 75. V soutěži by přibylo 29 párů ve dvanácti sloučeních, z toho 22 párů pořízených v témže dni. Šest vztahů zachytilo toto pravidlo navíc proti tělu s původní hlavou, devět vztahů původního pravidla vynechalo. `summary.csv` · `changes.csv.gz`

| Panel | Správné / přidané páry | Změna druhového ARI |
|---|---:|---:|
| 2019–2020 | 428 / 429 | +0,09449 |
| 2021–2022 | 639 / 646 | +0,09532 |
| Řidší výběr | 27 / 28 | +0,02129 |
| Výběr podle setkání | 21 / 32 | +0,00408 |
| Pátý úplný panel | 450 / 450 | +0,06001 |

Při původně určeném postupu kalibrace vzniklo osm správných vztahů u dvou různých želv. Požadavek alespoň tří správně spojených zvířat nebylo možné splnit. Výše uvedená čísla příslušejí předem zaznamenané kontrole s nulovým prahem, samotný kalibrovaný model nezasáhl. Na dalších čtyřech dřívějších panelech byly k dispozici hlavy jen u části fotek a některé identity se překrývaly s vývojem modelu. Pevnou kontrolu proto ověřujeme při úplném novém výpočtu na dalších snímcích. `calibration_directed.csv` · `coverage.csv` · [Další ověření](../169_turtle_cross_side_transfer/protokol.md)

Při samostatném hledání opačného pohledu našel nový adaptér správnou želvu jako první u 762 ze 1 745 dotazů. Původní hlavový adaptér dosáhl 767 a zmrazený model 743. V testu u všech 500 fotek chyběla informace o orientaci. U 483 použitelných hlav jsme ji odhadli z obrazu stejně jako na označených snímcích. Na jednotlivých pěti hlavních panelech dosáhla celková správnost odhadu stran 74,7 až 82,6 %. Nový adaptér měl 98 304 učených parametrů. Během 96 dávek použil 989 různých fotek ze 132 možných želv s dostupnými oběma stranami. `retrieval.csv` · `side_accuracy.csv` · `training_batches.csv` · [Protokol](protokol.md)

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.turtle_cross_side_heads
python -m experiments.turtle_head_direction
python -m experiments.turtle_cross_side_evaluation
```
