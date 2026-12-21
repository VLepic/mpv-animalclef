# Jak se rysí změna projeví v ARI všech čtyř druhů

Pro hlavní metriku původní soutěže, průměr čtyř druhových ARI, je přírůstek proti 84 na dvou rysích panelech **+0,00236 a +0,00337**. Ostatní druhy mají v párovém srovnání stejné predikce, takže výběr jejich konkrétní sestavy tento rozdíl nemění. Podle této metriky se nyní vyhodnocuje i podmínka pro frontu. [Oprava metriky a školní soutěž](../157_species_mean_ari/README.md)

Ve všech **32** místních kombinacích s přesným soutěžním počtem **2 409 snímků** zvýšilo rysí přeskupení 135 společné ARI. Zisk se pohyboval od **+0,00265 do +0,02076**. Kombinace mění výběr ostatních druhů nebo jejich shluky. Sdílejí fotografie, jejich počet neudává počet nezávislých testů. `panels.csv` · `summary.csv`

| Rysí část | Počet variant | Rozsah změny jednoho společného ARI | Změna průměru čtyř druhových ARI |
|---|---:|---:|---:|
| Smíšený panel 946 | 16 | +0,01270 až +0,02076 | +0,00236 |
| Nový panel 946 s omezením na jedince | 16 | +0,00265 až +0,01306 | +0,00337 |

Každý úplný panel obsahuje 946 rysích, 689 mločích, 500 želvích a 274 ještěřích fotografií. Mločí i želví predikce odpovídají výchozí obrazové metodě nebo plánovaným opravám 107 a 75 na příslušných označených datech. Ještěří sady pocházejí z opakovaných odchytů jiného druhu a zastupují chybějící označené soutěžní ropušníky. U každé dvojice srovnávaných predikcí mají ostatní druhy totožné přiřazení. Společné ARI bylo u všech úplných variant ověřeno také přímým výpočtem nad třídami s druhově odlišenými názvy. Skutečné veřejné složení a skóre budou známy až při odevzdání. `pair_counts.csv` · [Protokol](protokol.md) · `decision.json`

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_combined_ari
```
