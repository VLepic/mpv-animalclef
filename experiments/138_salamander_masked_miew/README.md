# Mločí LoRA pro pohled shora a zprava

Na první odložené sadě našel adaptér správnou boční fotografii jako prvního souseda u **11 ze 195** hřbetních dotazů, původní MiewID u **4 ze 195**. Na druhé sadě uspěly oba u **3 ze 185**. Ani jeden ze dvou nezávisle učených adaptérů nepřinesl dostatečně přesné připojování celých skupin. Při kontrole na obou odložených sadách byl nejsilnější návrh každého modelu větve s adaptérem chybný. Soutěžní CSV jsme neodeslali. `retrieval.csv` · `top_groups.csv` · `decision.json`

| Odložený panel | Skutečné dvojice shora–zprava | Párová AP celého snímku | Samotné tělo | Tělo po adaptaci |
|---|---:|---:|---:|---:|
| První, 689 fotek | 523 | 0,01485 | 0,01596 | 0,01685 |
| Druhý, 689 fotek | 506 | 0,00602 | 0,00720 | 0,00718 |

Oba panely mají odlišné jedince. Učíme-li na první polovině, využijeme 466 fotek 195 jedinců pro trénink a dalších 223 fotek 98 jedinců pro kalibraci. V opačném směru jsou tyto počty 434/194 a 255/97. Dřívější galerie MiewID může obsahovat jiné fotky některých hodnocených jedinců; v tabulce vyhledávání uvádíme i výběr mimo tuto galerii. Zdrojový model jsme reprodukovali na 64 snímcích. LoRA v poslední konvoluci má 19 840 parametrů. Během 96 dávek jsme hledali skutečné shody mezi pohledy a mezi záporné příklady zařazovali i vzhledově podobné jiné mloky. [Předem napsaný protokol](protokol.md) · `folds.csv` · `reproduction.csv`

Porovnáváme čistě hřbetní skupinu s čistě pravostrannou. Skóre zohledňuje nejlepší dostupnou podporu pro každou fotografii v obou skupinách. Vyzkoušeli jsme vzájemně první skupiny a jednorázové optimální párování s možností ponechat každou skupinu samostatnou. U varianty těla s adaptérem a datem bylo při podmínce zásahu u tří různých mloků správných nanejvýš 33,3 % přidaných párů na jedné kalibraci a 6,5 % na druhé. Cíl byl 90 %. Odložené panely používají aproximaci kroku 107 z hustotních skupin 109. Soutěžní vstup přesně odpovídá plánovanému souboru 107. `calibration.csv` · `evaluation.csv`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.salamander_masked_miew
python -m experiments.salamander_masked_assignment
```
