# Rozdělení mločích skupin podle hřbetní kresby zarovnané podle hlavy

Dvojici žláz na hlavě se podařilo automaticky najít na 765 ze 784 označených hřbetních fotek a na 379 z 391 soutěžních. Podle polohy žláz jsme zarovnali čtyři oblasti žluté kresby. Obrazová podobnost pokryla 69 624 ze 76 245 možných soutěžních dvojic alespoň ve dvou oblastech. Na označených mlocích dosáhla samotná kresba zřetelně slabšího rozpoznání jedince než dřívější obrazové příznaky. Průměrná přesnost (AP) je počítána ze všech použitelných hřbetních dvojic daného panelu. `quality.csv` · `pair_quality.csv`

| Hodnocení | Kresba zarovnaná podle hlavy | Embeddingy a lokální shody | Kombinace |
|---|---:|---:|---:|
| Původní odložená sada | 0,132 | 0,779 | 0,754 |
| První polovina, model učený na druhé | 0,041 | 0,659 | 0,663 |
| Druhá polovina, model učený na první | 0,056 | 0,660 | 0,641 |

Při přísném dělení kombinovaný model s pětiprocentním kalibračním prahem na druhé polovině správně odstranil 19 z 19 vztahů, ARI +0,00438. Na první polovině, na jedincích mimo galerii v původním holdoutu i na soutěžních skupinách nevytvořil žádné dělení. Tolerantnější pravidlo podle samotné kresby naučené odděleně na obou polovinách vyčlenilo stejnou jedinou fotku z největší soutěžní skupiny s 52 snímky. To by přerušilo 51 vztahů. Model učený v původním rozdělení tento zásah nepodpořil. Na označených datech stejná tolerantní varianta zasáhla ve skupinách o pěti a devíti fotkách. Výsledky nesplnily předem určené podmínky pro odevzdání. `calibration.csv` · `groups.csv` · `evaluation.csv`

Logistická regrese se učila v každém protokolu na všech hřbetních dvojicích vývojové sady. Kalibrace a hodnocení používají různé identity. Pro první a pátý percentil správných dvojic bylo v jednotlivých kalibracích k dispozici 80, 100 a 142 pozitivních párů s alespoň dvěma použitelnými oblastmi. Prahy se vybíraly před hodnocením. Skutečné identity soutěžních fotografií jsou neznámé. [Předem zapsaný postup](protokol.md) · [Zarovnání a porovnání kresby](../salamander_dorsal_landmarks.py) · [Vyhodnocení](../salamander_dorsal_landmark_evaluate.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_dorsal_landmarks
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_dorsal_landmark_evaluate
```
