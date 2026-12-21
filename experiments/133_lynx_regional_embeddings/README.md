# Stejný bok rysa ve zmrazeném a adaptovaném MegaDescriptoru

U 15 rysů, kteří nebyli použiti k tréninku původní LoRA ani k výběru epochy, našel globální adaptér na první pozici správného jedince u **356 ze 482** způsobilých dotazů. Zmrazený model uspěl u **348 ze 482**. Adaptér opravil 34 dřívějších záměn a u dalších 26 snímků původně správnou shodu ztratil. Při vyhledávání mezi fotkami všech 48 jedinců smíšeného panelu vzrostl počet správných výsledků pro stejných 482 dotazů z 285 na 308. MiewID dosáhl 424 a 396 správných výsledků v příslušných dvou scénářích. `retrieval.csv` · `first_neighbors.csv.gz`

| Samostatně vyhodnocení noví rysi | Globální zmrazený | Globální LoRA | MiewID |
|---|---:|---:|---:|
| Správný první soused při dostupné další fotce stejného boku | 348/482 | 356/482 | 424/482 |
| Párová průměrná přesnost (AP) | 0,40375 | 0,50257 | 0,71610 |

Ze stejného výřezu jsme v obou modelech získali celou mapu poslední vrstvy. Průměr přes všech 144 políček u všech 3 903 fotek reprodukoval archivovaný globální embedding s kosinem alespoň 0,9999995. Regionální model přidal k podobnosti globálního vektoru a MiewID shodu těla uvnitř masky a shodu šesti oblastí včetně odchylky od průměru těla. Páry potřebovaly platnou masku, shodnou levou nebo pravou orientaci a aspoň tři společné oblasti. Podmínka platila také pro globální kontrolu. Kalibrace pracuje s celými slučovanými skupinami. Vybírají se vzájemně první skupiny a u dvou vícečlenných skupin jsou potřeba dvě přímé shody bez společného snímku. [Protokol](protokol.md) · `reproduction.csv` · `thresholds.json`

| Sada | Globální LoRA s MiewID, správné / přidané | Po přidání regionálních příznaků |
|---|---:|---:|
| Kalibrace | 20/20 | 15/15 |
| Všech 946 označených snímků | 6/6 | 7/8 |
| Samostatně shlukovaní noví jedinci | 5/5 | 5/6 |
| Další panel A | 0/0 | 0/0 |
| Další panel B | 0/0 | 0/1 |
| Starší holdout | 0/0 | 3/3 |
| Doplňková sada | 1/3 | 1/3 |

Panely A a B mají navzájem oddělené identity. S jinými uvedenými kontrolami mohou sdílet snímky. V soutěži by regionální metoda přidala 50 vztahů při osmi sloučeních. Na B přidala jediný chybný vztah a na A žádný. CSV jsme proto neodeslali. Dosavadní rysí kandidát 84 používá samostatně ověřené pravidlo založené na více referencích. `evaluation.csv` · `added_pairs.csv` · `decision.json`

Měření lze zopakovat z kořene projektu následujícími příkazy.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_regional_embeddings
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_regional_eval
```
