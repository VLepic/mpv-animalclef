# 35 – Sladění nastavení s vydaným kódem HSU Lab

Navazuje na odevzdání 58532464 s veřejným ARI 0,60411. Obě varianty používají stejných 1 152 označených holdout snímků jako pokus 34. První varianta mění shlukování a párování při původních čtyřepochových vahách. Druhá se liší delším tréninkem MiewID pro rysy a mloky. Kalibrace a trénink používají snímky ze stejné lokální galerie. [Předchozí experiment](34_hsu_lab_reprodukce_a_f.md) · [Vydaná konfigurace HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/tree/4692cc1f97f8ae4cfd6eab0005432c10566244dd)

## Párování a shlukování

| Parametr | Odevzdání 58532464 | Sladěný běh |
|---|---:|---:|
| Globální shortlist fáze A | 80 | 300 |
| Klíčové body SIFT ve fázi A | 512 | 1 024 |
| Snímky pro kalibraci SIFT | 160 | 200 |
| Kalibrace embeddingů | až 250 000 galerijních dvojic | všechny dvojice v galerii |
| Kandidáti na centroid při spojování v A | 16 | všechny centroidy nad druhovým prahem |
| Rysi ve fázi B | obě větve z globálního shortlistu | všechny páry stejného pohledu, mezi boky vzájemných top 5 na převráceném MiewID |
| Mloci ve fázi C | vstup 512 px, limit 512 bodů | vstup 768 px, limit 2 048 bodů |
| Želvy ve fázích C a F | vstup 512 px, limit 512 bodů | vstup 1 024 px, limit 1 024 bodů a shortlist 50 |

Sladěný běh používá HDBSCAN podle tabulky 8, spojování podle reprezentantů i u želv a skóre bez příměsi Jaccardu. Ve fázi B nejprve spojuje rysí shluky mezi boky, potom ze stejného pohledu. Článek ve fázi E popisuje tři spojení shluků. Vydaný vstupní bod předá mezivýstup rovnou do F a sladěný běh dělá totéž. Pro vysoké rozlišení u želv používáme maximum čtyř kosinů mezi originálními a převrácenými embeddingy jako základ pro shortlist 50. Želví checkpoint a přesný seznam kandidátů použitý autory nahrazujeme vlastními výstupy. [Lokální implementace](../../experiments/hsu_reproduction/aligned.py) · [Vydaný vstupní bod](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/03_inference.py)

## Dotrénování

Rysi se učí při 512 px s dávkou osm a adaptivním ArcFace se třemi subcentry na identitu. První tři epochy trénují hlavu, dalších 25 jemně dolaďuje celý MiewID. Margin 0,2 až 0,5 vychází z četnosti snímků dané identity. Nastavení Adam a rampa learning rate vycházejí ze zveřejněné konfigurace. Checkpoint vybíráme podle rank-1 na identitách odložených z galerie. Transformace tréninkových snímků používá PIL, OpenCV a torchvision.

Mloci používají 512 px, 30 epoch, dávku 32 po čtyřech snímcích na identitu, semihard triplet loss s marginem 0,2 a Adam s kosinovým poklesem learning rate. Checkpoint vybíráme podle ARI na trénovací galerii přes stejnou mřížku HDBSCAN jako ve vydaném tréninkovém skriptu. Dávka 32 při plném tréninku napoprvé překročila paměť RTX 5070 Ti. Přepočet aktivací při zpětném průchodu umožnil dávku zachovat a obnovovat statistiky batch normalization do stavu po původním průchodu. Používáme zpřístupněné obecné váhy MiewID-msv3 a vlastní data z našeho validačního rozdělení. Želví MiewID je z pokusu 34. [Kód tréninku](../../experiments/hsu_reproduction/aligned_train.py) · [Rysí konfigurace HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/configs/lynx_arcface.yaml) · [Mločí trénink HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/train/train_salamander_triplet.py)

Rysí trénink obsahoval 1 131 fotek a výběr checkpointu 118 fotek oddělených podle identity uvnitř galerie. Nejlépe vyšla osmá epocha z 28 s rank‑1 **0,88983**. Mločí trénink použil 306 fotek z galerie po vyřazení jednotlivých snímků a vybral první epochu z 30 s trénovacím ARI **0,27645**. Pro oba tréninky ověřujeme oddělení výběru checkpointu od všech holdout ID. `../../experiments/results/09_hsu_aligned/weights/LynxID2025.json` · `../../experiments/results/09_hsu_aligned/weights/SalamanderID2025.json` · `../../experiments/results/09_hsu_aligned/train.log`

Samotné miew embeddingy jsme porovnali na holdoutu podle kosinu. Párové AP zahrnuje všechny dvojice. Rank‑1 počítáme pro dotazy s další fotkou stejné identity v holdoutu a vyřazujeme samotný dotaz. `../../experiments/results/09_hsu_aligned/miew_holdout_comparison.json`

| Druh | Párové AP předchozí → nové váhy | Rank‑1 předchozí → nové váhy |
|---|---:|---:|
| Rysi | 0,52791 → 0,53721 | 0,77419 → 0,75806 |
| Mloci | 0,13954 → 0,12979 | 0,35950 → 0,37603 |

## Samostatné porovnání limitu SIFT

Kapacitu SIFT jsme porovnali pro všech 12 720 neuspořádaných dvojic stejného vzorku 160 galerijních snímků na druh, při rozlišení 512 px pro obě konfigurace. Párové AP používá jen počet shod LightGlue a pravé identity dvojic. Sloupce nad prahem uvádějí počet skutečně stejných a různých jedinců při prahu spojování reprezentantů v A. `../../experiments/results/09_hsu_aligned/sift_calibration_comparison.json`

| Druh | Párové AP při 512 | Párové AP při 1 024 | Správné dvojice nad prahem 512 → 1 024 | Chybné dvojice nad prahem 512 → 1 024 |
|---|---:|---:|---:|---:|
| Rysi | 0,13729 | 0,21373 | 13 → 66 | 0 → 7 |
| Mloci | 0,39343 | 0,41254 | 22 → 36 | 0 → 0 |
| Želvy | 0,20523 | 0,26693 | 35 → 40 | 352 → 261 |

Při holdout výpočtu vynecháváme koncové sloupce dávky, které u všech snímků obsahují jen maskované doplnění. Na 256 rysích dvojicích daly plné a zkrácené dávky shodné počty shod.

## Holdout výsledky

Všechny tři běhy mají totožných 1 152 označených snímků i pravých identit. Celkové ARI počítáme najednou přes všechny snímky. Ještěří graf D má na celém soutěžním souboru 274 fotek, 213 shluků a přesně stejných 100 spojených dvojic jako odevzdání 58532464. Ještěří identity v holdoutu nemáme. `../../experiments/results/08_hsu_full/combined_k80_p512/metrics.json` · `../../experiments/results/09_hsu_aligned/short_k300_p1024/metrics.json` · `../../experiments/results/09_hsu_aligned/long_k300_p1024/metrics.json`

| Varianta | Rysi | Mloci | Želvy | Celkové ARI |
|---|---:|---:|---:|---:|
| Odevzdaná varianta 58532464 | 0,36301 | 0,45367 | 0,57724 | 0,44866 |
| Sladěné nastavení a původní váhy | **0,44370** | 0,43618 | 0,57692 | 0,51001 |
| Sladěné nastavení a delší trénink | 0,44335 | **0,47481** | 0,57692 | **0,51038** |

Sladění párování přidalo 0,06135 celkového ARI při původních vahách. Delší trénink přidal dalších 0,00037 do celkového ARI a u mloků zvedl ARI o 0,03863 při stejném nastavení párování. Mločí výsledek tím překonal odevzdanou variantu o 0,02114. Rysí přínos je vidět už s původními vahami.

Želví spojování podle reprezentantů ve fázi A zvětšilo největší holdout shluk z 24 na 121 fotek a snížilo ARI z 0,62966 na 0,24350. Fáze F ho zvýšila na 0,57692. Konečný výsledek je tak blízko odevzdané variantě, přestože jsou mezivýsledky výrazně odlišné.

## Soutěžní export

Na soutěžních datech jsme spustili sladěné nastavení s delším tréninkem. Export má všech 2 409 řádků v pořadí vzorového CSV a druhový prefix každého shluku odpovídá metadatům. Položky v tabulce počítáme z konečných predikcí. `../../experiments/results/09_hsu_aligned/long_k300_p1024/submission_hsu_aligned_long.csv` · `../../experiments/results/09_hsu_aligned/long_k300_p1024/metrics.json`

| Druh | Snímky | Počet shluků 58532464 → 58555711 | Největší shluk 58532464 → 58555711 | Dvojice ve stejném shluku 58532464 → 58555711 |
|---|---:|---:|---:|---:|
| Rysi | 946 | 307 → 167 | 92 → 128 | 19 542 → 33 711 |
| Mloci | 689 | 388 → 369 | 52 → 46 | 1 830 → 1 738 |
| Želvy | 500 | 191 → 96 | 12 → 30 | 773 → 2 837 |
| Ještěři | 274 | 213 → 213 | 7 → 7 | 100 → 100 |

Odevzdání **58555711** má veřejné ARI **0,54651**, tedy o **0,05760 méně** než dosavadní maximum **0,60411**. Na stejném lokálním holdoutu přitom získalo 0,06172 ARI. Kaggle vrátilo stav `COMPLETE` a prázdné pole `Description`. SHA256 staženého souboru souhlasí s místním exportem. [Výpis Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · [Ověření výsledku](../../experiments/results/09_hsu_aligned/long_k300_p1024/kaggle_result.json)

## Diagnostika poklesu na Kaggle

Pravidla kurzové soutěže potvrzují, že veřejný a neveřejný leaderboard hodnotí dvě části skrytého testu. API u obou našich odevzdání vrací veřejné skóre. Přesný podíl kurzové soutěže zůstal neověřený. U původního AnimalCLEF 2026 Kaggle uvádí přibližně 52 % testu pro neveřejný leaderboard, tedy přibližně 48 % pro veřejný. Shodná ID obou soutěží potvrzují shodný soubor snímků. Shoda rozdělení mezi leaderboardy zůstává neověřená. [Kurzová pravidla](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/rules) · [Leaderboard původní soutěže](https://www.kaggle.com/competitions/animal-clef-2026/leaderboard)

Na lokálním holdoutu jsme z hotových predikcí 1 000krát vybrali 184 z 384 snímků pro každý ze tří označených druhů. Sladěná varianta vyhrála ve všech vzorcích. Medián změny ARI byl +0,06185 a 5. až 95. percentil ležel mezi +0,03375 a +0,08660. Test měří citlivost na náhodné zmenšení našeho holdoutu. Skutečný veřejný výřez Kaggle a zastoupení jeho identit zůstávají neznámé. `../../experiments/results/09_hsu_aligned/post_submission_diagnostics.json`

Největší odchylka vznikla u želv ve fázi A. Samotný HDBSCAN dal na soutěžních snímcích největší shluk 13 fotek. Následné tranzitivní spojování podle reprezentantů vytvořilo shluk 352 z 500 fotek a zvýšilo počet spojených dvojic z 942 na 62 024. Vydaný mezivýstup HSU Lab po A má největší shluk 11 a celkem 984 spojených dvojic. Náš postup i vydaný kód spojují dvě skupiny, když nad prahem centroidové podobnosti stačí jeden pár reprezentantů s více než 20 shodami. Po rozdělení podle data a závěrečném spojování zůstalo 2 837 želvích dvojic oproti 773 v odevzdání 58532464. [Spojování v našem kódu](../../experiments/hsu_reproduction/stage_a.py#L182) · [Spojování v kódu autorů](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_a_cluster_level_merge.py) · [Vydaný mezivýstup](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/precomputed/cached_intermediates/base_clustering.csv)

Kontrola na stejném HDBSCAN a se stejnými fázemi C a F vynechala pouze spojování podle reprezentantů. Želví holdout ARI se zvýšilo z **0,57692 na 0,58969**. Na 500 soutěžních fotkách klesl počet spojených dvojic z 2 837 na 755 a největší shluk z 30 na 10. ARI shody s vydanou želví predikcí autorů vzrostlo z 0,37959 na 0,84023. Jde o shodu dvou predikcí. Správnost soutěžních spojů hodnotí Kaggle. `../../experiments/results/09_hsu_aligned/post_submission_diagnostics.json` · [Vydaná predikce HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/submission/submission.csv)

Konkrétní odchylka v kódu zůstala také v želví F. Naše implementace znovu kontroluje limit přírůstku 30 dvojic po každém spojení. Vydaná implementace filtruje podle původních velikostí a po spojení kontroluje velikost výsledného shluku. Kandidáty také řadí podle více kritérií. Při shodných vstupech do F dala vydaná pravidla stejné soutěžní shluky jako naše F. Na holdoutu měnila predikce a zvýšila ARI z 0,57692 na 0,62262. [Naše F](../../experiments/hsu_reproduction/refine.py#L223) · [Vydaná F](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_f_seaturtle_signed_relation_repair.py) · `../../experiments/results/09_hsu_aligned/post_submission_diagnostics.json`

U rysů vznikla další velká odchylka už v HDBSCAN. Počet soutěžních dvojic ve shlucích se zvýšil z 13 146 na 26 173 před dalším spojováním. Po fázi B měla sladěná varianta 33 711 dvojic, předchozí 19 542 a HSU Lab 15 821. U mloků zůstal největší soutěžní shluk 46 fotek oproti osmi v CSV autorů. Ještěří shluky v obou našich CSV jsou totožné. Z veřejného souhrnného skóre zatím nelze určit podíl jednotlivých druhů na poklesu. `../../experiments/results/09_hsu_aligned/post_submission_diagnostics.json`

Ve fázi A používáme izotonickou regresi scikit-learn na unikátních dvojicích naší galerie. Vydaný kód kalibruje pomocí Wildlife Tools se spline interpolací na trénovací části a volí primární embedding a HDBSCAN pomocí mřížky. Při kontrole rysího shortlistu na stejných embeddingách a stejných galerijních dvojicích vyměnila samotná změna kalibrace 1 119 z 161 463 dvojic za 1 149 nových. Dopad této samostatné změny na konečné ARI jsme zatím neměřili. [Naše kalibrace](../../experiments/hsu_reproduction/stage_a.py#L135) · [Kalibrace a výběr ve vydaném kódu](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_a_global_clustering.py) · `../../experiments/results/09_hsu_aligned/post_submission_diagnostics.json`

## Opakování

```bash
export PYTHONPATH=/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m experiments.hsu_reproduction.local --aligned
python -m experiments.hsu_reproduction.aligned --training short --split holdout
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.hsu_reproduction.aligned_train
python -m experiments.hsu_reproduction.aligned --training long --split holdout
python -m experiments.hsu_reproduction.aligned --training long --split test
```
