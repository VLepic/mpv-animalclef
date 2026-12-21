# Maskovaný rysí adaptér mezi skutečnými soutěžními fotkami

Přeskupení 135 zvýšilo ARI označených rysů **na všech čtyřech smíšených sestavách** proti vstupní metodě 84. Každá obsahovala 460 označených a 486 soutěžních fotografií. Na první populaci se zisk opakoval v obou různých soutěžních prostředích, stejně tak u druhé populace. Zůstává tím podložené naplánované odevzdání 135 na 13. prosince. `evaluation.csv` · `decision.json`

| Odložení rysi | Fotky / zvířata | Změna ARI v prvním okolí | Změna ARI ve druhém okolí |
|---|---:|---:|---:|
| A, všichni | 460 / 25 | +0,27612 | +0,30963 |
| B, všichni | 460 / 23 | +0,11004 | +0,09059 |
| A, jen jedinci mimo původní galerii | 265 / 6 | +0,39139 | +0,40615 |
| B, jen jedinci mimo původní galerii | 275 / 9 | +0,04378 | +0,03535 |

Fotografie dvou označených populací pocházejí od různých rysů. Obě soutěžní okolí sdílejí 26 fotografií. Souhlas samotných soutěžních změn je výrazně nižší než jejich počet. Mezi stejnými 486 soutěžními obrázky měla množina změněných párů proti plnému soutěžnímu vstupu Jaccardův index 0,290 až 0,387. Při výměně pouze označené populace byl mezi oběma výpočty přibližně 0,43. Na panelu A s prvním okolím klesl přírůstek ARI po vynechání nejvlivnějšího zvířete na −0,0155. Pravé identity soutěžních snímků neznáme. `stability.csv` · `leave_one_out.csv`

Pro každý panel jsme z obrazových příznaků a místních přímých i zrcadlených shod sestavili celou původní predikci, opravy 84 i přeskupení 135. Na samostatných A a B se obě výsledná přiřazení přesně shodují s dřívějším archivem ve všech párech. `reproduction.csv` · `panels.csv.gz` · [Protokol](protokol.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.lynx_mixed_neighbours
```
