# Přesná shoda tří adaptérů na odložených mlokách

Na prvním 689snímkovém panelu přinesla shoda všech tří modelů **+0,00599 ARI**, na druhém **+0,03289**. Na původním 384snímkovém holdoutu třetí trénink při kalibraci neschválil žádný zásah, takže společný výsledek zůstal na **0,48479**. Všech šest nových adaptérů má vlastní váhy, 96 tréninkových dávek a seznam identit pro učení a kalibraci. `evaluation.csv` · `individual_models.csv` · `splits.csv.gz`

| Panel | Potvrzené komponenty | Správně přidané páry / přidané | Správně rozpojené páry / rozpojené | Změna ARI mimo galerii |
|---|---:|---:|---:|---:|
| První, 689 fotek | 23 | 0/0 | 47/51 | +0,00391 |
| Druhý, 689 fotek | 36 | 22/23 | 53/56 | +0,03873 |
| Původní holdout, 384 | 0 | 0/0 | 0/0 | 0 |

U každého panelu jsou hodnocení jedinci vynecháni ze všech tří odpovídajících tréninků i kalibrací. Z původního tréninku 144 jsme přesně obnovili vybrané komponenty a skóre. Při vynechání kterékoliv jednotlivé změny zůstalo na prvním panelu nejméně +0,00477 ARI a na druhém +0,02948. Podmínka zlepšení na všech třech celých sadách splněna nebyla. `leave_one_out.csv` · `changed_pairs.csv` · `decision.json` · [Protokol](protokol.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.salamander_consensus_training
OPENBLAS_NUM_THREADS=4 python -c 'from experiments.salamander_consensus_predictions import calibration_data; import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(2); calibration_data()'
python -m experiments.salamander_consensus_predictions
python -m experiments.salamander_consensus_transfer
```
