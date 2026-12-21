# 34 – Lokální reprodukce fází A–F podle HSU Lab

Experiment používá stejných 2 409 soutěžních obrázků jako původní AnimalCLEF 2026. Predikce vznikají ze snímků, vlastních vah dotrénovaných na galerii a našich přepočítaných lokálních shod ještěrů z pokusu 33. Pravidla fází vycházejí z práce Chen, Shen a Hsu. Veřejné váhy finálních druhových modelů v repozitáři chybějí. [Článek HSU Lab](https://ceur-ws.org/Vol-4283/paper327.pdf) · [Stav checkpointů v repozitáři](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/checkpoints/README.md) · [Lokální ještěří shody](33_jesteri_hsu_sift_a_skvrny.md)

## Nastavení reference

MiewID-msv3 jsme dotrénovali samostatně pro rysy, mloky a želvy. Rysi a želvy používají ArcFace s třemi prototypy na identitu a pevným úhlovým marginem 0,5. U mloků používáme semihard triplet loss s kosinovou vzdáleností. Čtyři epochy při 384 px trénují poslední skupinu bloků, koncovou konvoluci a parametry závěrečné normalizace. Pro fázi F želv jsou vlastní dotrénované embeddingy z originálu a převrácené fotky při 440 px. Základní globální vstupy používají černé doplnění na čtverec a rozlišení 512 px pro MiewID, 384 px pro MegaDescriptor-L-384 a 518 px pro MegaDescriptor-DINOv2. [Kód modelů a tréninku](../../experiments/hsu_reproduction/features.py)

Holdout obsahuje 384 snímků u každého z rysů, mloků a želv. Výběr s pevným seedem drží všechny holdout snímky jedné identity pohromadě. Modely a kalibraci fitujeme na snímcích z oddělené galerie. Výsledky stávající pipeline počítáme z archivovaných predikcí pro přesně stejných 1 152 ID. Soutěžní část ještěrů lze porovnat podle struktury shluků, protože jejich identita v lokálních datech chybí. [Rozdělení dat](../../experiments/hsu_reproduction/data.py) · [Společný validační protokol](00_validace.md)

| Fáze | Lokální implementace |
|---|---|
| A | Druhový primární embedding podle tabulky 7, DINOv2, izotonická kalibrace a SIFT + LightGlue. Pro ještěry průměr kosinů MiewID a DINOv2. HDBSCAN s velikostmi podle tabulky 8, potom kontrola reprezentantů shluků. |
| B | Rysí shody stejného pohledu a porovnání boků po zrcadlení pravého. Spoje mají limit velikosti 80 snímků. |
| C | Druhová pravidla pro kandidáty mloků, konsenzus čtyř HDBSCAN návrhů u želv a ověření ještěřích párů pomocí SIFT a ALIKED. |
| D | Nové souvislé komponenty ještěřího grafu podle tabulky 12. Používáme naše lokální matice ze snímků. |
| E | Normalizace těla mloka pomocí HSV a PCA, výřez u výrazné žluté skvrny, MiewID a geometricky ověřený SIFT. Pravděpodobnost páru odhaduje lokálně fitovaná logistická regrese. |
| F | Rozdělení želvích shluků podle data a nové spoje podle podobnosti MiewID a lokálního ověření. Referenční běh sleduje zveřejněný kód s prahem 0,50 a maximální velikostí 16. |

Výchozí lokální běh používá shortlist 80, nejvýše 512 SIFT bodů na snímek, 16 blízkých kandidátů na centroid a kalibrační vzorek 160 obrázků na druh. Ve fázi B porovnáváme páry v globálním shortlistu. Ve fázi C želv znovu využíváme lokální shody z 512px vstupu. Vydaný kód počítal vybrané želví shody při 1 024 px. Nastavení je přizpůsobené dostupné kartě a dovoluje měřit každou fázi na stejném holdoutu. [Fáze A](../../experiments/hsu_reproduction/stage_a.py) · [Fáze B, C, D a F](../../experiments/hsu_reproduction/refine.py) · [Fáze E](../../experiments/hsu_reproduction/regions.py)

## Výsledky reference

| Druh | Holdout ARI po HDBSCAN | Holdout ARI po celé A | Holdout ARI po F | Dosavadní ARI na stejných snímcích | Finální shluky v soutěžním CSV |
|---|---:|---:|---:|---:|---:|
| Rysi | 0,269243 | 0,270253 | 0,305063 | 0,353099 | 293 |
| Mloci | 0,393226 | 0,402514 | 0,402514 | 0,489053 | 361 |
| Mořské želvy | 0,614813 | 0,159804 | 0,552991 | 0,889217 | 120 |
| Ještěři | — | — | — | — | 213 |
| **Dohromady** | **0,382126** | **0,258484** | **0,399408** | **0,523052** | **987** |

Rysům přidala fáze B na holdoutu 0,034810 ARI. U mloků přineslo spojení reprezentantů v A zisk 0,009289 a fáze C a E zachovaly shluky po A. U želv spojování reprezentantů snížilo počet holdout shluků z 96 na 45 a ARI z 0,614813 na 0,159804. Fáze F následně ARI zvedla na 0,552991. Fáze D na 274 soutěžních fotkách vytvořila 213 shluků a 100 párů. `../../experiments/results/08_hsu_full/reference_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/reference_k80_p512/holdout.csv`

Běh fází A–F nad připravenými embeddingy a deskriptory trval 611 s. Výstup má 2 409 jedinečných ID v pořadí vzorového souboru. SHA256 referenčního CSV je `654de92acc251db7c352d1e2d0540238f528caa42d0a5327741faa0d6954ab43`. `../../experiments/results/08_hsu_full/reference_k80_p512/submission_hsu_reference.csv` · `../../experiments/results/08_hsu_full/reference.log`

## Pokusy o zlepšení po dokončení reference

| Varianta | Rysi | Mloci | Želvy | Kombinované holdout ARI |
|---|---:|---:|---:|---:|
| Reference A–F | 0,305063 | 0,402514 | 0,552991 | 0,399408 |
| Vzájemní sousedé ve fázi A | 0,363010 | 0,453670 | 0,543357 | 0,443690 |
| Lokální shody jen jako kladný signál v A | 0,267643 | 0,404564 | 0,562404 | 0,365756 |
| Želvy z HDBSCAN přímo do C a F | 0,305063 | 0,402514 | 0,577242 | 0,403315 |
| Mírnější dělení podle data ve fázi F | 0,305063 | 0,402514 | 0,173663 | 0,288643 |
| **Vzájemní sousedé u rysů a mloků + želvy z HDBSCAN do C a F** | **0,363010** | **0,453670** | **0,577242** | **0,448657** |
| Dosavadní pipeline | 0,353099 | 0,489053 | 0,889217 | 0,523052 |

Graf vzájemných sousedů míchá 25 % Jaccardovy podobnosti ze seznamů 20 nejbližších sousedů do skóre fáze A. Varianta s kladným lokálním signálem používá vyšší z globálního a původního kombinovaného skóre. Při mírnějším dělení želv jsme zachovali mezidatové hrany s kosinem alespoň 0,55 nebo 25 shodami SIFT + LightGlue. Zůstalo příliš mnoho spojů zděděných z fáze A a ARI kleslo. `../../experiments/results/08_hsu_full/reciprocal_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/local_support_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/turtle_no_a_merge_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/turtle_guard_k80_p512/metrics.json`

Nejlepší kombinace podle tohoto holdoutu získala **+0,049249** proti referenci A–F. Z dosavadní pipeline překonává na tomto výběru rysí větev o 0,009911 ARI. Výběr kombinace i měření proběhly na stejném holdoutu. Další soutěžní varianta měří dopad použití naší kontroly skvrn ve fázi D v počtech shluků a párů. Má 248 ještěřích shluků a 29 dvojic, čistá fáze D měla 213 shluků a 100 dvojic. U všech tří CSV jsme ověřili pořadí a úplnost 2 409 ID i druhové prefixy. Prošlo 49 projektových testů. `../../experiments/results/08_hsu_full/combined_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/combined_k80_p512/submission_hsu_combined.csv` · `../../experiments/results/08_hsu_full/lizard_spots_k80_p512/submission_hsu_lizard_spots.csv`

## Kaggle

Upravená varianta `combined` dosáhla veřejného ARI **0,60411** v odevzdání **58532464**. Překonala předchozí maximum 0,47044 o **0,13367**. Variantu jsme zvolili podle kombinovaného holdout ARI 0,448657. Soutěžní výsledek zahrnuje nové predikce všech čtyř druhů. Kaggle API vrátilo stav `COMPLETE` a SHA256 nahraného souboru se shoduje s místním exportem. Kontrola před dalším odevzdáním potvrdila, že API u tohoto běhu vrací stejnou poznámku jako u 58529085. [Odevzdání na Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · `../../experiments/results/08_hsu_full/combined_k80_p512/submission_hsu_combined.csv` · [Ověření skóre a hashe](../../experiments/results/08_hsu_full/combined_k80_p512/kaggle_result.json)

## Srovnání odevzdaného CSV s vydaným řešením HSU Lab

Ověřili jsme shodu všech 2 409 `image_id` a SHA256 finálního souboru HSU Lab proti jejich README. V každém datasetu počítáme dvojice fotek, které dané řešení zařadilo do stejného shluku. Společné dvojice figurují v obou predikcích. Rozdíl veřejných ARI na obou leaderboards je 0,14500. [Vydané CSV HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/submission/submission.csv) · [Hash a skóre autorů](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/README.md) · [Naše odevzdání](../../experiments/results/08_hsu_full/combined_k80_p512/kaggle_result.json)

| Druh | Shluky my / HSU Lab | Největší shluk my / HSU Lab | Dvojice my / HSU Lab | Dvojice společné oběma |
|---|---:|---:|---:|---:|
| Rysi | 307 / 218 | 92 / 71 | 19 542 / 15 821 | 9 833 |
| Mloci | 388 / 455 | 52 / 8 | 1 830 / 483 | 257 |
| Želvy | 191 / 167 | 12 / 10 | 773 / 807 | 657 |
| Ještěři | 213 / 213 | 7 / 7 | 100 / 100 | 99 |

Rozdíl u mloků vzniká už v HDBSCAN ve fázi A. Největší náš shluk obsahuje 52 snímků a tvoří 1 326 z 1 830 našich spojených dvojic. HSU Lab těchto 52 fotek rozložilo do 31 svých shluků. V našem referenčním běhu bez Jaccardu obsahoval největší mločí shluk 25 fotek. U rysů přidala naše fáze B 6 246 dvojic, zveřejněný postup HSU Lab přidal po stejné fázi 4 231. U želv po F zůstalo 116 dvojic pouze u nás a 150 pouze u HSU Lab. `../../experiments/results/08_hsu_full/combined_k80_p512/metrics.json` · `../../experiments/results/08_hsu_full/reference_k80_p512/metrics.json` · [Mezivýstup HSU Lab po A](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/precomputed/cached_intermediates/base_clustering.csv)

V A má zveřejněný kód HSU Lab shortlist 300 snímků, 1 024 SIFT bodů a kalibrační vzorek 200 obrázků. U nás jsou tyto hodnoty 80, 512 a 160. Rysí konfigurace autorů uvádí 25 epoch a výchozí mločí trénink 30 epoch při rozlišení 512 px. Náš běh používá čtyři epochy při 384 px a omezené dotrénování konce páteře. V B autoři porovnávají všechny rysí páry stejného pohledu a pro protilehlé boky vybírají pět vzájemných sousedů z převrácených embeddingů. My bereme obě větve z globálního shortlistu 80. V mločí C mají 768px vstup a limit 2 048 SIFT bodů. [Konfigurace rysího tréninku](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/configs/lynx_arcface.yaml) · [Mločí trénink](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/train/train_salamander_triplet.py#L194) · [Fáze A v repozitáři](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_a_global_clustering.py#L364) · [Fáze B](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_b_lynx_orientation_merging.py) · [Fáze C](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_c_cluster_pair_verification.py#L255)

Tabulka 17 článku uvádí 452 mločích a 143 želvích shluků. Ve vydaném finálním CSV jsme napočítali 455 a 167. Vstupní bod repozitáře volá verzi fáze E, která předá vstupní CSV přímo dál. Tabulka výše používá skutečné předpovědi z vydaného souboru. [Tabulka 17 v článku](https://ceur-ws.org/Vol-4283/paper327.pdf#page=17) · [Průchod fází E ve vydaném kódu](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/03_inference.py#L328)

## Opakování

```bash
export PYTHONPATH=/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch
export HF_HUB_CACHE=/config/home/.cache/huggingface/hub
OPENBLAS_NUM_THREADS=4 python -m experiments.hsu_reproduction.features
OPENBLAS_NUM_THREADS=4 python -m experiments.hsu_reproduction.run
OPENBLAS_NUM_THREADS=4 python -m experiments.hsu_reproduction.run --variant combined
```

Spouští se z `/workspace`. Varianty použijí stejné výřezy, embeddingy a cache vypočítaných párů. [Vstupní bod](../../experiments/hsu_reproduction/run.py)
