# Mločí většina na šesti sadách se skutečnými soutěžními sousedy

Ve všech šesti smíšených sadách většinové opravy zvýšily ARI označených snímků o **0,01561 až 0,06046**. U jedinců mimo galerii byl nejmenší zisk **0,01307**. Po započtení každé dvojice pouze jednou bylo správných **37 z 39 nově spojených** a **167 ze 187 rozpojených** vztahů. Žádná dvojice nebyla na jedné sadě přidána a na jiné odebrána. `evaluation.csv` · `changed_pairs.csv` · `decision.json`

| Odložené označené fotografie | Náhodní soutěžní sousedé | Sousedé včetně velké soutěžní skupiny |
|---|---:|---:|
| První, 344 označených v každé sadě | +0,06046 ARI | +0,01619 |
| Druhé, 344 označených v každé sadě | +0,04205 | +0,02122 |
| Původní holdout, 268 označených v každé sadě | +0,01561 | +0,04657 |

Každá sada obsahuje 689 fotografií. Celou soutěžní metodu 107 včetně referenčních bank a všechny příslušné modely jsme přepočítali se soutěžními i označenými sousedy ve stejném shlukování. Hodnocení používá pouze známé identity. Sady sdílejí část fotografií a hodnotí změnu podmínek u již zkoumaných populací. V příslušné trojici modelů všechny známé hodnocené identity chybějí v učení i kalibraci nových adaptérů. `panels.csv.gz` · [Protokol](protokol.md)

Při cíleném přimíchání původní 52členné soutěžní skupiny zůstalo pohromadě 51, 51 a 52 původních snímků. Do těchto tří skupin se nově dostalo 28, 17 a 8 označených fotek od 24, 17 a 8 různých známých jedinců. Je tak přímo doloženo, že velká skupina v těchto sadách připojuje různá zvířata. Identita původních 52 soutěžních fotografií zůstává skrytá. `large_group.csv`

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.salamander_mixed_parents
OPENBLAS_NUM_THREADS=3 python -m experiments.salamander_mixed_vote
```
