# Společné přeskupení rysů pomocí adaptérů MiewID a MegaDescriptor

Přidání druhého obrazového modelu k maskovanému MiewID z pokusu 135 zhoršilo ARI na smíšeném panelu 946 fotek o **0,03754**, na 546 fotkách rysů mimo původní galerii o **0,03954**. Na druhém panelu o 946 snímcích byl přírůstek **0,00215**. Výsledky nepodpořily výměnu naplánovaného rysího adaptéru za kombinaci. `evaluation.csv` · `decision.json`

| Další odložená sestava | Rozdíl ARI vůči 135 |
|---|---:|
| Původní holdout, 384 fotek | +0,02893 |
| Další sada, 512 fotek | −0,36234 |
| Panel A, 460 fotek | −0,30284 |
| Panel B, 460 fotek | +0,02876 |
| Nejvýše 20 snímků na jedince, 519 fotek | −0,07631 |

Oba adaptéry se učily na stejných 15 vývojových rysech. Hlavní párový model kombinoval celkové a maskované podobnosti s regionálními podobnostmi odpovídajících oblastí boku z prostorově trénovaného MegaDescriptoru. Učení párového modelu použilo 479 fotek, samostatná kalibrace 610. Kalibrace vybrala režim slučování s prahem 0,38. Součástí pokusu byla i kontrola s globálními podobnostmi a běžným adaptérem ze stejných dávek. Původní postup 135 byl reprodukován na všech jedenácti sestavách včetně soutěžní s nulovým rozdílem v párovém přiřazení. `reproduction.csv` · `leave_one_out.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=2 python -m experiments.lynx_two_backbones
```
