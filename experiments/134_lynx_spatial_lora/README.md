# Druhová LoRA učená podle kresby rysího boku

Na 946 odložených fotografiích 48 rysů, jejichž fotky oba nově naučené adaptéry při vývoji neviděly, vzrostla párová AP zmrazeného MegaDescriptoru z **0,18548** na **0,23189** s běžnou LoRA a na **0,24132** po doplnění prostorové ztráty. Oba adaptéry určily správného prvního souseda u 402 z 815 způsobilých dotazů. Prostorová varianta opravila 24 jednotlivých záměn běžného adaptéru a u dalších 24 ztratila správného souseda. Samostatný MiewID vyšel ve stejných podmínkách na 607/815. `retrieval.csv` · `first_neighbors.csv.gz`

| Panel / globální párová AP | Zmrazený MegaDescriptor | Běžná LoRA | LoRA s prostorovou ztrátou | MiewID |
|---|---:|---:|---:|---:|
| Smíšený, 946 fotek | 0,18548 | 0,23189 | 0,24132 | 0,51094 |
| A, 460 fotek | 0,39698 | 0,51908 | 0,54853 | 0,79805 |
| B, 460 fotek dalších jedinců | 0,29202 | 0,33885 | 0,33952 | 0,62390 |

Oba adaptéry začínají ze stejného zmrazeného modelu a aktualizují 98 304 parametrů. Během 96 dávek dostaly přesně stejné dvojice skutečných různých fotek. Ze 479 trénovacích snímků 15 rysů vstoupilo 304 do párových dávek a všech 479 do počátečních klasifikačních prototypů. Pět rysů má ve vývojovém výběru jediný snímek. Na konci pevně stanovené čtvrté epochy jsme uložili váhy. Žádné fotografie 13 kalibračních ani 48 vyhodnocovaných jedinců se při učení nepoužily. Ve společné párové regresi se oba modely srovnávají na stejných kandidátech s viditelným stejným bokem. [Protokol](protokol.md) · `training_batches.csv` · `control_adapter.pt` · `spatial_adapter.pt`

| Shlukování vycházející z metody 84 | Běžná LoRA s regionálními příznaky, správné / přidané | Prostorově učená LoRA se stejnými příznaky |
|---|---:|---:|
| Kalibrace | 11/11 | 8/8 |
| Smíšený panel | 6/17 | 5/5 |
| Panel A | 6/7 | 0/0 |
| Panel B | 1/1 | 0/0 |
| Doplňková sada | 1/3 | 1/3 |

Prostorová metoda by na soutěži přidala 42 párů a všechny navrhl také globálně trénovaný kontrolní adaptér s regionálními příznaky. Na dvojici identitně oddělených panelů A a B po kalibraci nenavrhla žádné sloučení. Soutěžní CSV jsme neodeslali. `evaluation.csv` · `thresholds.json` · `decision.json`

Reprodukce používá uložené vstupy z pokusu 133 a archiv průchodu zmrazenou částí MegaDescriptoru.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_spatial_lora
```
