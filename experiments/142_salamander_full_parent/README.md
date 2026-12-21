# Mločí adaptér proti úplné soutěžní metodě

Na dvou sadách po 689 fotografiích zvýšilo přeskupení s adaptérem MiewID ARI o **0,08437 a 0,01624**. Na původním holdoutu s 384 fotografiemi kleslo ARI o **0,00613**. U zvířat mimo galerii se ARI zvýšilo pouze na první ze tří sad. Široké přeskupení proto zůstává místním experimentem. `adapter_evaluation.csv` · [Protokol](protokol.md)

| Odložené fotografie | Úplný postup 107 | Skvrny | Skvrny a tělo | Skvrny, tělo a LoRA | Změna s LoRA mimo galerii |
|---|---:|---:|---:|---:|---:|
| První sada, 689 | 0,36930 | 0,45456 | 0,43830 | 0,45367 | +0,05112 |
| Druhá sada, 689 | 0,45319 | 0,45211 | 0,46032 | 0,46943 | −0,00138 |
| Původní holdout, 384 | 0,48479 | 0,45260 | 0,47995 | 0,47866 | −0,04802 |

Kontrola na všech 689 soutěžních fotografiích a na původním holdoutu reprodukovala archivované přiřazení každé dvojice po každé z kontrolovaných etap. Pro původní holdout se pomocné shlukování skvrn nejprve počítá na všech 390 fotografiích jeho původního rozdělení, poté se vybere 384 snímků HSU. Zkouška čtyř modelových variant na všech třech sadách přesně obnovila i archivované výsledky 140 při použití jeho původních výchozích skupin. `hsu_controls.csv` · `post_controls.csv` · `adapter_controls.csv`

Na nových sadách jsme znovu spočítali slučování podle reprezentantů, celého těla a hlavy, kontrolu pigmentových skvrn, obrazové veto, narovnání hřbetní kresby a pět opakování kontroly hustoty. Každá z obou posledních bank mohla čerpat ze všech 699 označených fotografií mimo příslušnou sadu. Na prvním panelu byly všechny reference od jiných jedinců. Na druhém pocházelo sedm referenčních fotek od přítomných jedinců. Proti bance vylučující společné jedince se výsledné přiřazení lišilo u devíti dvojic. `evaluation.csv` · `mixed_references.csv.gz`

Dvě nové sady se nepřekrývají ani podle jedince. Učicí a kalibrační fotografie pro obrazové veto a dělení podle kresby pocházejí u obou z opačné sady. Stejně jako v produkci používá HSU původní galerii a původní kontrola pigmentových skvrn své uložené váhy a prahy. První panel obsahuje 281 fotografií z původní galerie a 184 fotografií z původní ladicí sady, druhý 276 a 252. Původní holdout se s oběma novými sadami částečně překrývá. `../109_salamander_density_transfer/panels.csv` · `../109_salamander_density_transfer/pattern_fit.csv.gz`

Z kořene projektu se výpočet spouští v uvedeném pořadí.

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.salamander_full_parent
python -m experiments.salamander_parent_references
OPENBLAS_NUM_THREADS=3 python -m experiments.salamander_parent_post
OPENBLAS_NUM_THREADS=3 python -m experiments.salamander_parent_replay
```
