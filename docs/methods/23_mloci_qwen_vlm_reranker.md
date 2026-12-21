# 23 – Mloci a Qwen3-VL s LoRA

Pilot dokončen 18. 11. 2026. Měřili jsme, zda malý VLM přidá správná spojení shluků mezi pohledem shora a zprava a zlepší celkové ARI metody D.

## Vstup a trénink

Qwen3-VL-Reranker-2B dostal dvojici SAM RGB výřezů celého těla s poměrem stran zachovaným černým doplněním na 352 × 352 px. Dávka používala 121 vizuálních tokenů na snímek. Instrukce zaměřila porovnání na rozmístění a tvar žlutých skvrn na hlavě a těle. Skóre je rozdíl logitů `yes` a `no`. Vizuální enkodér byl zamražený a jeho výstupy se počítaly jednou na potřebný snímek. [Použité váhy a revize](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/tree/4bd860ac4f15ad1897a214615cccc700f8f71818) · `../../outputs/salamander_vlm_reranker/config.json`

LoRA s rankem 8 a alpha 16 učila jen projekce Q a V v posledních čtyřech blocích dekodéru, celkem **229 376 parametrů**. Trénink v BF16 používal **190 pozitivních dvojic od 51 jedinců a 1 048 těžkých negativů** výhradně z původní galerie. Negativa se vybrala z nejbližších různých jedinců podle původního a projektovaného DINOv2. Použili jsme váženou binární cross entropy, AdamW s LR 0.0002, efektivní dávku 16 a dvě epochy. Podle AP na ladicí sadě vyhrála **první epocha** s AP 0.005176, druhá měla 0.004774. Základní Qwen dosáhl na stejných kandidátech AP 0.004907. `../../outputs/salamander_vlm_reranker/train_pairs.csv` · `../../outputs/salamander_vlm_reranker/training_history.csv` · `../../outputs/salamander_vlm_reranker/adapter`

## Lokální validace

Porovnávali jsme jen jednopohledové shluky z původní metody D. Každý shluk zastupuje snímek nejbližší jeho průměrnému embeddingu DINOv2. Seznam kandidátů je sjednocení top 16 párů podle projekce DINOv2 a top 16 podle kladného počtu shod LightGlue, vybraných z obou směrů. Dvě různé známé identity se nespojují. Vzájemně nejlepší dvojice shluků se může spojit po překročení prahu vybraného na ladicí sadě. Na 438 ladicích dotazech bylo 5 799 kandidátů a na 390 holdout dotazech 5 443. Stejný seznam použily obě verze Qwenu i kontrola s DINOv2. `../../outputs/salamander_vlm_reranker/selection.json`

| Varianta | Tuning ARI | Holdout ARI | Holdout AP kandidátů | Nové správné dvojice shora–zprava | Nové chybné dvojice |
|---|---:|---:|---:|---:|---:|
| **D · žluté skvrny + SuperPoint/LightGlue** | **0.468147** | **0.489104** | — | 0 | 0 |
| D + projekce DINOv2 na stejných kandidátech | 0.466953 | 0.486596 | 0.008022 | 0 | 3 |
| D + základní Qwen3-VL | 0.467549 | 0.488265 | 0.008502 | 0 | 1 |
| D + Qwen3-VL s LoRA | 0.467549 | 0.485766 | 0.007813 | 0 | 4 |

Ladicí sada vybrala metodu D. LoRA změnila holdout ARI o **−0.003337** proti D a přidala čtyři chybné dvojice fotek. Z 208 skutečných dvojic shora–zprava metoda D nechala 201 ve dvou různých shlucích. Z nich 196 splňovalo pravidla pro propojení a kandidátní seznam obsahoval přímou hranu pro **82**. Výsledek pilotu nedává podklad pro větší trénink tohoto nastavení na MetaCentru.

## Prostředí a kontrola

Celý lokální běh trval **8 min 14 s** na RTX 5070 Ti a špička paměti alokované PyTorchem byla **6 243 MiB**. Načtení uložených vah trvalo 3,9 s a skórování běželo okolo 71–72 dvojic za sekundu. Stávající úložiště stačilo. Použité verze zahrnují Transformers 5.23.0, PEFT 0.21.3 a Accelerate 1.16.0. PEFT a Accelerate jsou uložené v izolovaném adresáři `models/qwen_reranker_dependencies`.

ARI a shody byly znovu spočítány z uložených predikcí. Ověření zahrnuje shodu s archivem metody D, původ trénovacích dvojic a volbu epochy a prahů. Výstup z cache se u kontrolní dvojice přesně shodoval s nativním zpracováním Qwenu. Na dalších 16 dvojicích se po načtení adaptéru a při původním dávkování skóre shodovalo až na zaokrouhlení při zápisu CSV. Při odlišném dávkování byly rozdíly logitů do 0.065. Prošlo devět souvisejících regresních testů.

Příkaz pro opakování je `python tools/run_salamander_vlm_reranker.py` z `/workspace`. Výsledek je z lokálního holdoutu a kandidát čeká na případné schválení Kaggle odevzdání. `../../outputs/salamander_vlm_reranker/metrics.json` · `../../outputs/salamander_vlm_reranker/comparison.csv` · `../../outputs/salamander_vlm_reranker/holdout_candidates.csv` · `../../outputs/salamander_vlm_reranker/verification.json`
