# 37 – Rysi, lokální deskriptory srsti jako doplněk k LightGlue

24. 11. 2026. Výchozí rysí větev HSU má na 384 odložených fotkách ARI **0,36301**. Nejvyšší naměřené ARI **0,37264** dal další průchod, který spojuje shluky podle LightGlue a předtrénovaného HardNetu na větším okolí bodu. Tatáž kombinace s HardNetem dotrénovaným na rysích výřezech dosáhla **0,36915**. Veřejné ARI kombinovaného odevzdání na Kaggle stouplo z 0,60475 na **0,60684**. `../../experiments/lynx_patch_matching/run/lightglue_metrics.json` · `../../experiments/lynx_patch_matching/run/partitions.csv`

## Rozdělení a kandidáti

Ze starší galerie jsme vyloučili všechny identity přítomné na holdoutu. Zbývajících 11 identit s pohledem zleva či zprava jsme seřadili podle četnosti a střídavě přidělili do tréninku a ladění. Pro nový deskriptor a jeho prahy jsou tak jedinci oddělení. Pro výběr kandidátů jsme ponechali původní galerijně dotrénovaný MiewID. U každé boční fotky vybíráme 12 nejbližších fotek téhož boku podle kosinové podobnosti. Bereme sjednocení obou směrů. `../../experiments/lynx_patch_matching/run/images.csv`

| Část | Fota / identity | Fotky s použitelnými body | Účel |
|---|---:|---:|---|
| Trénink | 249 / 6 | 218 | Naučení lokálního deskriptoru |
| Ladění | 185 / 5 | 152 | Prahy podle 1 686 párů, z toho 320 různých jedinců |
| Holdout | 384 / 36 | 257 | 2 346 stejnobočních kandidátů, z toho 1 022 párů stejného rysa |

Na holdoutu má 266 fotek známý levý či pravý bok. Lokální skóre je nulové při chybějící segmentaci nebo nedostatku bodů. ARI zahrnuje všech 384 fotek včetně čelních, zadních a neurčených pohledů.

## Deskriptory a dotrénování

Z uloženého výřezu těla SAM bereme šedotónový obraz o delší straně 512 px. Po detekci SIFT vybereme nejvýše 192 různých středů podle síly odezvy a vzdálenosti od okraje masky. Tytéž body popíšeme RootSIFTem, předtrénovaným HardNetem Liberty a dotrénovaným HardNetem. HardNet čte výřez 32 × 32 zarovnaný podle orientace bodu, se stranou odpovídající 6× nebo 10× velikosti klíčového bodu OpenCV. Výstup má 128 rozměrů. HSU LightGlue používá původní celosnímkové body, takže pokus měří i doplňkovou hodnotu porovnávání uvnitř masky těla. [Implementace](../../experiments/lynx_patch_matching/run.py)

Dotrénování běželo na RTX 5070 Ti po 250 krocích AdamW s rychlostí 0,0001. V každé dávce bylo 48 uměle transformovaných dvojic téhož výřezu a 48 dvojic ze skutečných fotek. Skutečné korespondence navrhl RootSIFT na snímcích stejného jedince a boku, s poměrem vzdáleností pod 0,76 a prostorovým ověřením. Tak vzniklo 4 174 párů výřezů z 238 dvojic fotek. Trénujeme poslední konvoluční vrstvy s tripletovou ztrátou a těžkými negativy v dávce. Na náhodném přehledu 48 dvojic jsou vedle skvrn také jednolité či málo ostré oblasti. Korespondence jsou automatické odhady a 4 111 z nich připadá na pouhé dva tréninkové rysy. `../../experiments/lynx_patch_matching/run/pseudo_examples.png` · `../../experiments/lynx_patch_matching/run/training.csv` · `../../experiments/lynx_patch_matching/run/hardnet_lynx.pt`

Při testu vyžadujeme vzájemnou nejbližší shodu a poměr vzdáleností pod 0,85. RANSAC hledá skupinu odpovídající společné rotaci, posunu a měřítku s tolerancí 5 px. Bodové skóre vyžaduje pokrytí alespoň tří buněk o straně 32 px na každém snímku. Počet uznaných shod omezujeme dvojnásobkem menšího počtu obsazených buněk. Ověřujeme jednu geometricky konzistentní část těla, takže výrazná změna postoje může část dobrých shod vyřadit.

## Výsledek přidání k současné metodě

Ve druhém průchodu je skóre dvojice součtem log(1 + počet shod LightGlue) a 0,25 × log(1 + bodové skóre). U každé varianty nastavujeme práh těsně nad nejvyšší skóre chybné dvojice na ladění. Na holdoutu spojujeme původní shluky sestupně podle síly návrhu, každý původní shluk nejvýše jednou. Kontrolou je stejný dodatečný průchod pouze s LightGlue. [Implementace fúze](../../experiments/lynx_patch_matching/lightglue.py) · `../../experiments/lynx_patch_matching/run/scores_lightglue.csv`

| Dodatečné hodnocení | AP dvojic | Správné / chybné při rozpočtu ≤ 13 chyb | Přidané správné / chybné dvojice po sloučení shluků | Rysí ARI |
|---|---:|---:|---:|---:|
| Výchozí shluky HSU | — | — | 0 / 0 | 0,36301 |
| LightGlue | 0,7929 | 420 / 11 | 8 / 0 | 0,36368 |
| LightGlue + RootSIFT na těle | 0,8007 | 444 / 13 | 8 / 0 | 0,36368 |
| LightGlue + HardNet 6× | 0,7967 | 431 / 11 | 72 / 6 | 0,36881 |
| LightGlue + HardNet 10× | 0,7994 | **443 / 11** | **121 / 13** | **0,37264** |
| LightGlue + dotrénovaný HardNet 6× | 0,7976 | 437 / 12 | 72 / 6 | 0,36881 |
| LightGlue + dotrénovaný HardNet 10× | 0,7991 | **439 / 11** | **76 / 6** | **0,36915** |

Rozpočet 13 chyb je diagnostika pořadí párů na holdoutu (1 % z 1 324 negativních kandidátů, zaokrouhleno dolů). Sloupce pro shluky používají samostatný práh z ladění. Jediný spoj dvou skupin může přidat řadu dalších správných i chybných dvojic. Tím se vysvětluje rozdíl mezi počty ve sloupcích.

Samostatné slučování podle bodového skóre dosáhlo s RootSIFTem 0,36881, s předtrénovaným HardNetem 6× / 10× pak 0,37222 / 0,36865 a s dotrénovaným 0,36856 / 0,36697. Také MiewID získal po přidání dotrénovaného deskriptoru při 13 chybách více správných kandidátů (407 → 485), jeho přísný slučovací práh ale přidal jen čtyři správné dvojice a ARI stouplo na 0,36335. `../../experiments/lynx_patch_matching/run/metrics.json` · `../../experiments/lynx_patch_matching/run/comparison.json`

## Přenos výsledku

U vítězné varianty klesl počet rysích shluků ze 172 na 161. Ze 121 nových správných dvojic připadá 66 na rysa 05 a 45 na rysa 62. Po vyřazení těchto dvou identit z hotových predikcí zůstalo 176 fotek a ARI na nich vzrostlo z 0,43676 na 0,44902. Při spojení s aktuální mločí a želví větví se celkové lokální ARI na 1 152 fotkách posunulo z **0,44896 na 0,45651**. S dotrénovanou variantou 10× vyšlo **0,45376**. [Výchozí kombinace s mločími skvrnami](../../experiments/spot_segmentation/HSU_SPOT_EVIDENCE.md)

Na dalším vzorku má smysl ověřit pevnou variantu LightGlue + předtrénovaný HardNet 10×. Její prvenství pochází ze srovnání více konfigurací na jednom holdoutu. Výsledek podporuje přidání informace o okolí bodu. Přínos samotného dotrénování vůči předtrénovaným vahám se na širším výřezu nepotvrdil.

## Soutěžní odevzdání

Dne 24. 11. 2026 získalo odevzdání **58823156** na Kaggle veřejné ARI **0,60684**. Oproti odevzdání 58559320 se skóre zvýšilo o **0,00209**. Do jeho rysí větve jsme přidali předtrénovaný HardNet 10× s LightGlue a prahem 3,871201010907891 z ladění. Na 946 rysích snímcích bylo použitelných 826 sad deskriptorů. Zpracovali jsme 7 501 kandidátních dvojic. Počet shluků klesl z 307 na 269 a přibylo 505 dvojic zařazených do společného shluku. CSV má všech 2 409 řádků podle vzoru, z nichž 287 změnilo přiřazení. Všechny změny se týkají rysů. Kaggle potvrdilo dokončení s prázdnou poznámkou. SHA256 zpětně staženého souboru souhlasí s exportem. `../../experiments/lynx_patch_matching/run/competition/submission_lynx_hardnet.csv` · `../../experiments/lynx_patch_matching/run/competition/manifest.json` · [Ověřené skóre](../../experiments/lynx_patch_matching/run/competition/kaggle_result.json) · [Export](../../experiments/lynx_patch_matching/export.py)

## Opakování

Z kořene projektu, s původními SAM maskami a archivovanými embeddingy a shluky HSU:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
python -m experiments.lynx_patch_matching.run
python -m experiments.lynx_patch_matching.compare
python -m experiments.lynx_patch_matching.lightglue
```

SHA256 manifestu rozdělení a počtů bodů je `50144cd46f518ec7ff8b3acb4322195cbb200bd3515b0b1b6d69821e4b569903`. Všechny nové výpočty a uložené výstupy jsou v [adresáři experimentu](../../experiments/lynx_patch_matching).
