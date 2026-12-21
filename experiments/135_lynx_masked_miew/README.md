# Přeskupení rysů podle těla na maskovaných fotografiích

**Výsledek na Kaggle** · Veřejné ARI 0.60781 · [Odevzdání 59720300](odevzdani/kaggle_result.json)

Odevzdání **59720300** získalo 11. prosince veřejné skóre **0,60781**. Přeskupení rysů snížilo skóre výchozí želví a mločí varianty 59720272 o **0,00390** z 0,61171. V tomto odevzdání přibylo vůči skutečnému základu 21 338 rysích párových vztahů a 1 014 jich zaniklo. `odevzdani/zelvy_podle_data_mloci_podle_shlukovani_rysi_podle_maskovaneho_tela_miew_lora.csv` · [Potvrzení Kaggle](odevzdani/kaggle_result.json) · `odevzdani/plan.json` · [Výsledek výchozího odevzdání](../107_salamander_density_repeats/odevzdani/kaggle_result.json)

Na 946 označených fotkách se rysí ARI zvýšilo z **0,33814 na 0,34757**. Na 546 fotkách jedinců mimo původní trénovací galerii stouplo z **0,36311 na 0,57208**. Model na soutěžních fotkách vytváří 64 skupin z 946 rysích fotek. Vůči interní metodě 84 přidává 21 328 párových vztahů a 1 014 jich ruší. Na doplňkových panelech 136 i ve společné čtyřdruhové kontrole 137 lokální zisk přetrval. `rysi_preskupeni_podle_maskovaneho_tela_miew_lora.csv` · `manifest.json`

| Odložené rysí snímky | Změna ARI po přeskupení s celým snímkem | Výřez | Výřez, tělo a okolí | Včetně LoRA pro tělo |
|---|---:|---:|---:|---:|
| Smíšených 946 fotografií | −0,02245 | −0,01581 | −0,04043 | +0,00943 |
| Jedinci mimo galerii | +0,17752 | +0,18957 | −0,06313 | +0,20898 |
| Jedinci z původní galerie na jiných fotografiích | +0,10219 | +0,07875 | +0,04963 | +0,11887 |
| Panel A | +0,26918 | +0,26946 | +0,01452 | +0,28166 |
| Panel B, odlišní jedinci od A | +0,06309 | +0,04771 | +0,06656 | +0,03953 |
| Dřívější holdout | +0,02439 | +0,03676 | +0,09466 | +0,05860 |
| Doplňková sada | +0,34401 | +0,34776 | −0,04452 | +0,34682 |

Každý sloupec používá vlastní práh a způsob slučování vybraný na oddělené kalibraci. Čísla vyjadřují změnu proti stejným výchozím skupinám. Na smíšeném panelu bylo z 55 593 nových vztahů správných 12 664 a z 2 033 rozpojených vztahů bylo původně chybných 1 848. Největší skupina v této predikci obsahovala 379 fotek, v soutěži 175. Na původním holdoutu by po vynechání nejvlivnějšího jedince ARI kleslo o 0,10029. Na smíšené sadě byl nejnižší takový výsledek −0,00148. `evaluation.csv` · `sensitivity.csv` · `choices.json`

MiewID ze soutěžního základu jsme aplikovali na celý původní snímek, výřez, výřez s neutrálním okolím a výřez se zakrytým zvířetem. Poslední varianta zachovává tvar siluety. Ze 3 903 fotek mělo 3 549 použitelnou SAM masku. Na 64 kontrolních snímcích měl obnovený celý model proti uloženému vektoru kosinus minimálně 0,99989. Adaptér v poslední konvoluci před GeM používá 19 840 parametrů. Do počátečních klasifikačních prototypů vstoupilo 410 použitelných fotek 15 jedinců, během čtyř pevných epoch se do párových dávek dostalo 317 různých fotek. Párová regrese využívá také současnou skupinu, orientaci a podobnost k pátému sousedovi. Průměrná vazba s kalibrovaným prahem párové pravděpodobnosti 0,30 přeskupuje celý panel. U dvojic s chybějící maskou se použije kontrola z celého snímku. [Protokol](protokol.md) · `reproduction.csv` · `training_batches.csv` · `adapter.pt`

Na 909 způsobilých dotazech smíšeného panelu našel původní MiewID podle celého snímku správného prvního souseda 656krát, podle samotného těla 687krát a po adaptaci těla 690krát. Na 15 jedincích mimo původní galerii stoupla párová AP z 0,60563 na 0,65148. Při hodnocení vyhledávání jsou do všech srovnávaných variant zahrnuté stejné dvojice s dostupnou maskou. `retrieval.csv`

Vlastní přeskupení rysů vychází z interních skupin 84. Lokální kontrola ověřila přesné složení CSV a hash u všech osmi kombinací dřívějších želvích, rysích a mločích úprav. Odevzdaná kombinace převzala všechny tři další druhy přímo z odevzdání 59720272. [Přenos na jinou skladbu rysů](../136_lynx_population_transfer/README.md) · [Kontrola ARI celé soutěžní sestavy](../137_all_species_ari/README.md) · `odevzdani/offline_checks.csv` · `odevzdani/manifest.json`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_masked_miew
python -m experiments.lynx_masked_partition
```
