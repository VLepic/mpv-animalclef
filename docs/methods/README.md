# Záznamy metod 00–40

Postupy, parametry a naměřené výsledky. Další pokusy shrnuje [rejstřík experimentů](../../experiments/README.md).

Společný protokol: [validace a význam metrik](00_validace.md).
Podrobný kontext: [souhrnná dokumentace](../METHODS_AND_RESULTS.md).

| Záznam | Rozsah | Výsledek |
|---|---|---|
| [01 – MegaDescriptor baseline](01_megadescriptor_baseline.md) | Všechny datasety | Lokální ARI 0.4778; Kaggle **0.17398** |
| [02 – A: původní RGB + MegaDescriptor](02_A_rgb_megadescriptor.md) | Mloci | ARI **0.0991** |
| [03 – B: SAM RGB + MegaDescriptor](03_B_sam_rgb_megadescriptor.md) | Mloci | ARI **0.1026** |
| [04 – C: SAM RGB + lokální shody](04_C_sam_rgb_superpoint_lightglue.md) | Mloci | ARI **0.3927** |
| [05 – D: žlutý vzor + lokální shody](05_D_spots_superpoint_lightglue.md) | Mloci | ARI **0.4891** |
| [06 – Segmentace SAM 3.1](06_sam31_segmentace.md) | Předzpracování mloků | 2077 výřezů; pixelová kontrola prošla |
| [07 – PCA a analýza embeddingů](07_pca_embeddingy.md) | Analýza | První dvě PC zachycují 8.67 % rozptylu |
| [08 – kNN, k = 3](08_knn_k3.md) | Doplňkový test | kNN accuracy a ARI bez odmítání, viz soubor |
| [09 – kNN, k = 5](09_knn_k5.md) | Doplňkový test | kNN accuracy a ARI bez odmítání, viz soubor |
| [10 – Kombinovaný submission](10_kombinovany_submission.md) | Všechny datasety | Kaggle **0.27383**, zlepšení **+0.09985** |
| [11 – SuperPoint/LightGlue](11_superpoint_lightglue.md) | Stavební blok C a D | Samostatně nehodnoceno; výsledky C a D |
| [12 – Rysi: SAM 3.1 + MegaDescriptor](12_rysi_sam31_megadescriptor.md) | Rysi | Původní ARI 0.1513 → SAM **0.1635** |
| [13 – Želvy: SAM 3.1 + MegaDescriptor](13_zelvy_sam31_megadescriptor.md) | Mořské želvy | Původní ARI 0.8258 → SAM **0.7825** |
| [14 – Rysi: fine-tuning MD](14_rysi_finetune_megadescriptor.md) | Rysi | ARI 0.1635 → **0.1763** |
| [15 – WildFusion pro rysy](15_rysi_wildfusion.md) | Rysi | ARI **0.2561**; změna +0.0797 |
| [16 – Silnější augmentace pro rysy](16_rysi_silnejsi_augmentace.md) | Rysi | ARI **0.1640**; změna -0.0123 |
| [17 – Submission: WildFusion rysů](17_submission_wildfusion_rysi.md) | Všechny datasety | Kaggle **0.36236**; změna **+0.08853** |
| [18 – Rysi: fine-tuning LightGlue](18_rysi_lightglue_finetune.md) | Rysi | ARI **0.2792**; změna +0.0231 |
| [19 – Mloci a WildFusion](19_mloci_wildfusion.md) | Mloci | Holdout ARI **0.4828** pro fúzi vybranou na tuning (-0.0063 proti D) |
| [20 – Mloci a možnosti dotrénování podle pohledu](20_mloci_analyza_pohledu.md) | Analýza mloků | 51 jedinců v galerii s oběma pohledy, 190 dvojic shora–zprava |
| [21 – Mloci a projekce DINOv2 mezi pohledy](21_mloci_dinov2_mezi_pohledy.md) | Mloci | Holdout ARI **0.4817**, proti metodě D **−0.0074** |
| [22 – Mloci a pokrytí kandidátů pro reranker](22_mloci_pokryti_kandidatu.md) | Analýza mloků | DINOv2 projekce v top 20 pokryla **5 ze 42** galerijních dotazů napříč pohledy |
| [23 – Mloci a Qwen3-VL s LoRA](23_mloci_qwen_vlm_reranker.md) | Mloci | Holdout ARI **0.4858** s LoRA a **0.4883** se základním Qwenem proti **0.4891** u D |
| [24 – Mloci a vlastní párový transformer nad SuperPointem](24_mloci_vlastni_transformer.md) | Mloci | Holdout ARI **0.4866** se všemi přípustnými dvojicemi a **0.4833** na shortlistu |
| [25 – Vyhodnocení experimentů a pořadí další práce](25_rekapitulace_a_priority.md) | Všechny druhy | Rysí zisk přežil vynechání každé z 57 identit. Ještěři tvoří 47,6 % všech dvojic spojených v odevzdaném CSV. |
| [26 – Odevzdání s dotrénovaným LightGlue pro rysy](26_submission_rysi_dotrenovany_lightglue.md) | Všechny druhy | Veřejné ARI **0,35738**, pokles o 0,00498 proti 0,36236 |
| [27 – Ještěři a lokální shody břišních skvrn](27_jesteri_lokalni_shody.md) | Ještěři | 37 401 dvojic. Geometrie a kontrola skvrn vytvořily 12 seskupených dvojic. |
| [28 – Mloci, detail hlavy a fine-tuning LightGlue](28_mloci_hlava_a_lightglue.md) | Mloci | Holdout 0,4850 pro kombinaci vybranou na tuning proti 0,4891 u D. |
| [29 – Odevzdání s lokálními shodami ještěrů](29_submission_jesteri_lokalni_shody.md) | Všechny druhy | Nové veřejné maximum **0,41899**, zisk +0,05663. |
| [30 – Odevzdání s grafem rysů a registrací ještěrů](30_submission_graf_rysi_registrace_jesteri.md) | Všechny druhy | Nové veřejné maximum **0,43898**, zisk +0,01999. |
| [31 – Rešerše lokálních shod, tréninku a metadat](31_reid_lokalni_shody_a_metadata.md) | Externí zdroje | Průměr jistot LightGlue, audit metadat a trénink CLIPu s textovými prototypy CARE. |
| [32 – HSU Lab na AnimalCLEF 2026 a porovnání ještěrů](32_animalclef_hsu_lab.md) | Všechny druhy | Shodných 2 409 testovacích ID. Graf HSU Lab zachoval všech našich 14 ještěřích dvojic a přidal 86. |
| [33 – Ještěři, lokální graf HSU Lab a kontrola břišních skvrn](33_jesteri_hsu_sift_a_skvrny.md) | Ještěři | 14 → 29 dvojic s ověřením skvrn. Veřejné ARI **0,47044**, zisk +0,03146. |
| [34 – Lokální reprodukce fází A–F podle HSU Lab](34_hsu_lab_reprodukce_a_f.md) | Všechny druhy | Upravená varianta 0,448657 na holdoutu a **0,60411** na Kaggle. |
| [35 – Sladění nastavení s vydaným kódem HSU Lab](35_hsu_sladeni_nastaveni.md) | Rysi, mloci, želvy | Holdout ARI **0,51038**, veřejné ARI **0,54651**. |
| [36 – Kde zlepšit variantu za 0,60411](36_moznosti_nad_060411.md) | Želvy, mloci, rysi | Doplnění želvích spojů zvýšilo celkové lokální ARI z 0,44866 na **0,51071**. |
| [37 – SIFT a HardNet jako doplněk k LightGlue](37_rysi_sift_hardnet.md) | Rysi | Lokální ARI 0,36301 → **0,37264** s předtrénovaným HardNetem, 0,36915 po dotrénování. Kaggle **0,60684** s předtrénovaným HardNetem. |
| [38 – Ještěři a HardNet na břišní kresbě](38_jesteri_hardnet.md) | Ještěři | Tři rozdělené dvojice. Kaggle **0,60449**, pokles o 0,00235. |
| [39 – HardNet pro mloky a želvy](39_mloci_zelvy_hardnet.md) | Mloci, želvy | Lokální ARI **0,48190** u mloků (10×) a **0,70225** u želv (6×). Kaggle jen se změnou želv **0,60873**. |
| [40 – Párové MLP a logistická regrese nad embeddingy](40_parovy_reranker_mlp.md) | Želvy, mloci | Želví HardNet s regresí **0,83183** lokálně, s MLP vybraným na kalibraci **0,80562**. U mloků bez zlepšení. Kaggle se želví regresí **0,60106**. |
| [41 – Mločí shluk 52, rysí galerie a nezávislá želví potvrzení](../../experiments/post40/README.md) | Mloci, rysi, želvy | Lokální ARI 0,46773 / 0,37280 / 0,82693. Soutěžní rozdělení 52 mloků je citlivé na vynechání fotky. Druhý průchod samotného HardNetu u želv přinesl na Kaggle **0,60948** (+0,00075). |
| [42 – Kde se ztrácejí shody rysů](../../experiments/lynx_candidate_audit/README.md) | Rysi | MiewID najde shodu v top 20 u 344/372 dotazů. Ideální ověření hran všech pohledů dává ARI 0,99336. |
| [43 – Párové ověření rysů napříč pohledy](../../experiments/lynx_pair_verifier/README.md) | Rysi | Kosinus MiewID 0,37264 → 0,41685, 543 správných a 0 chybných nových párů. Logistická regrese na holdoutu žádné sloučení nepřidala. Kaggle s kosinem 0,59733. |
| [44 – Pořadí souborů a metadata](../../experiments/metadata_order_audit/README.md) | Všechny druhy | U mloků odpovídá pořadí 69 nejsilnějších referencí MiewID přesně pořadí testovacích ID. |
| [45 – Mločí identita podle pořadí, obrazu a data](../../experiments/salamander_order/README.md) | Mloci | 531 predikovaných soutěžních skupin, při simulaci řazení ARI 0,38015 až 0,52472. Kaggle **0,76675** (+0,15727). |
| [46 – GPS a pozadí u ještěrů](../../experiments/lizard_context/README.md) | Ještěři | 34 ze 44 párů stejného predikovaného shluku s platnou GPS je vzdáleno nejvýše 50 m. |
| [47 – GPS při hledání dalších shod ještěrů](../../experiments/lizard_gps/README.md) | Ještěři | GPS do 50 m a ověření břišní kresby přidaly 1 dvojici. Stejnou našel i ALIKED bez GPS. Kaggle 0,76448 (−0,00227). |
| [48 – Určení hranic mločích identit podle kresby](../../experiments/salamander_boundary/README.md) | Mloci | Na odložených jedincích v simulovaných blocích vzrostlo průměrné ARI z 0,47849 na 0,63098. |
| [49 – Ověření mločí kresby bez pořadí](../../experiments/salamander_unordered/README.md) | Mloci | Na 384 fotkách slučování ponechalo ARI 0,46317. Dělení odstranilo jednu chybnou dvojici a dosáhlo 0,46382. |
| [50 – MiewID mezi pohledy u mloků](../../experiments/salamander_crossview_miew/README.md) | Mloci | Šest vyhrazených míst našlo 19 dříve rozdělených dvojic shora–zprava, dotrénované bloky 14. Po kalibraci zůstalo ARI 0,46382. |
| [51 – Vizuální srovnání hlavy mloka shora a zprava](../../experiments/salamander_crossview_review/README.md) | Mloci | U 19 dvojic od 13 jedinců jsme proti těžké záměně vybrali 16 správně, 3 zůstaly nerozhodnuté. |
| [52 – Automatické ověření pravé skvrny na hlavě mloka](../../experiments/salamander_gland/README.md) | Mloci | Plný model našel správný bok na prvním místě u 5 ze 13 dotazů. Kalibrované ARI 0,46382, při vynucení pěti návrhů podle teček a obrysu 0,47203. |
| [53 – Slepé vizuální párování subagentem GPT](../../experiments/salamander_visual_pilot/README.md) | Mloci | Na 12 panelech nalezl 3/6 dostupných partnerů, správně odmítl 5/6 prázdných dotazů. |
| [54 – Astra jako poslední kontrola mločích shluků](../../experiments/salamander_astra_checks/README.md) | Mloci | Detektor na nových snímcích 9/16 → 13/16. Kalibrované obrazové ARI 0,47353, s povinným potvrzením Astrou 0,46382. |
| [55 – Astra jako vizuální veto u všech druhů](../../experiments/all_species_astra/README.md) | Všechny druhy | Lokálně beze změny u rysů a želv, u mloků 0,47353 → 0,47127 po kontrole další fotkou. U ještěrů jeden sporný most z 30. |

Kaggle skóre v tabulce jsou veřejná ARI kombinovaných odevzdání. Veřejný leaderboard hodnotí veřejnou část skrytého testu. [Pravidla soutěže](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/rules) · [Ověřená ID odevzdání a hashe CSV](../KAGGLE_RESULTS.md)
