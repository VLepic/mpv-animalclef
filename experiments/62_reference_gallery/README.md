# Rozšíření galerie a odmítání neznámých jedinců

Žádný ze tří druhů nesplnil podmínky pro odevzdání. Použili jsme MiewID ve stejném rozlišení pro všechny fotky každého druhu, původní MegaDescriptor a druhový adaptér LoRA. Logistický model zohlednil absolutní podobnosti i odstupy od jiné nejbližší identity. Přesnost přijetí na ladění počítáme z predikcí mimo trénovací fold daného jedince. [Protokol](protokol.md) · [Implementace](../reference_gallery.py)

| Druh | Průměrná změna ARI na 384 fotkách ve čtyřech smíšených scénářích | Změna na doplňkových fotkách | Nové soutěžní páry |
|---|---:|---:|---:|
| `lynx/evaluation.csv` | +0,00058 | 0,00000 na 512 | 0 |
| `salamander/evaluation.csv` | 0,00000 | malá zbývající sada | 0 |
| `turtle/evaluation.csv` | 0,00000 | +0,00101 na 1 666 | 8 |

U rysů při zpřístupnění všech dostupných validačních referencí přibylo sedm správných párů, s původní galerií tři. Na soutěžních fotkách většinu skupin příliš málo fotek jednoznačně přiřadilo ke stejné identitě. U mloků žádný rozhodovací práh na ladění nesplnil požadovanou přesnost. U želv díky větší galerii hlasovalo 131 soutěžních fotek. Na společném holdoutu zůstaly želví shluky stejné i s plnou galerií. Ve scénáři bez referencí všech dotazovaných jedinců nedošlo na společných holdoutech ke změně přiřazení.

Čtyři smíšené scénáře sdílejí stejné snímky. Na doplňkové sadě vycházíme ze samostatného shlukování LoRA uloženého pro celý původní holdout. Na společných sadách porovnáváme se shluky odpovídajícími odevzdání 59514731. Doplňková a společná sada mohou obsahovat různé fotky téhož jedince. Ještěři nemají veřejně označenou galerii.

Reprodukce z kořene workspace:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.reference_bank
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.reference_gallery
```
