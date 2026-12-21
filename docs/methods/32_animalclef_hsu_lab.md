# 32 – HSU Lab na AnimalCLEF 2026 a porovnání ještěrů

Rešerše a audit z 19. 11. 2026. HSU Lab popisuje řešení původního AnimalCLEF 2026, z něhož vychází naše kurzová soutěž. Jejich zveřejněné CSV obsahuje přesně stejných 2 409 unikátních testovacích `image_id` jako naše metadata. Shodují se i počty snímků a identit v trénovacích sadách v tabulce 3. Článek uvádí veřejné ARI **0,74911**, neveřejné ARI **0,67537** a 4. místo v oficiální soutěži. Naše odevzdání 58527761 má **0,43898** na kurzovém leaderboardu. [Článek HSU Lab](https://ceur-ws.org/Vol-4283/paper327.pdf) · [Oficiální soutěž](https://www.kaggle.com/competitions/animal-clef-2026) · [Naše odevzdání](30_submission_graf_rysi_registrace_jesteri.md)

## Oficiální postup HSU Lab

V základní fázi A skórují obrazové páry tří druhů s trénovacími anotacemi pomocí globálních embeddingů a SIFT + LightGlue. Párová skóre kalibrují izotonickou regresí a z odvozených vzdáleností sestavují shluky pomocí HDBSCAN. Po shlukování prověřují kandidátní shluky na reprezentativních snímcích. Pro rysy používají primárně MiewID-msv3 dotrénované s ArcFace, pro mloky MiewID-msv3 dotrénované s triplet loss a pro želvy zamražený MegaDescriptor-L-384. Základní větev ještěrů bez trénovacích dat využívá kosinovou podobnost zmražených MiewID-msv3 a MegaDescriptor-DINOv2-518. Na vývojové variantě v tabulce 6 získali se SIFT + LightGlue ARI 0,45294 a s ALIKED + LightGlue 0,40178. [Článek, §3.1 a tabulky 6–8](https://ceur-ws.org/Vol-4283/paper327.pdf#page=7)

| Fáze | Změna | Kumulativní veřejné ARI | Přírůstek |
|---|---|---:|---:|
| A | Globální a lokální skóre, HDBSCAN a konzervativní spojování shluků | 0,58280 | |
| B | Spojování rysích shluků podle orientace | 0,62184 | +0,03904 |
| C | Ověření párů shluků mloků, želv a ještěrů | 0,62244 | +0,00060 |
| D | Nový graf ještěrů z lokálních shod na maskovaných výřezech | 0,71992 | +0,09748 |
| E | Tři další spojení mloků z normalizovaných výřezů těla a hlavy | 0,72138 | +0,00146 |
| F | Rozpojení a nová spojení párů mořských želv | 0,74911 | +0,02773 |

Autoři vybírali nastavení během vývoje podle veřejného leaderboardu. Přírůstky platí pro jejich postup a pořadí fází. Pro rysy pomohla hlavně spojení v rámci stejného pohledu. Ze 22 přijatých spojení jich 18 našli ve stejném pohledu a čtyři mezi boky po vodorovném převrácení pravého pohledu. Mločí fáze E použila HSV segmentaci skvrn, narovnání těla pomocí PCA, MiewID a geometricky ověřený SIFT. Přidala spoje jen u pohledů shora–shora a zprava–zprava. [Článek, §3.2, §3.5 a tabulka 15](https://ceur-ws.org/Vol-4283/paper327.pdf)

Repozitář obsahuje kód a uložené mezivýsledky pro CPU reprodukci. Implementace želví fáze F nejdřív rozdělí shluky podle data pořízení. Potom propojí vybrané dvojice díky podobnosti MiewID s využitím převrácených snímků a lokálním shodám. Text článku popisuje odstranění dvojic podle shody dvou obrazových signálů. Při případné reprodukci želví větve je proto potřeba uvést, kterou variantu měříme. V našem exportu má víc než jedno datum 41 ze 188 želvích shluků. [Repozitář HSU Lab](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering) · [Implementace fáze F](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_f_seaturtle_signed_relation_repair.py#L75) · [Článek, §3.6](https://ceur-ws.org/Vol-4283/paper327.pdf#page=14)

## Audit grafu ještěrů

HSU Lab použil SAM 3 s promptem `horned lizard`, ořízl tělo podle obdélníku kolem masky a začernil pixely mimo masku. Pro všech 37 401 neuspořádaných párů získal počty shod ALIKED + LightGlue a SIFT + LightGlue. Hraniční podmínky jsou ALIKED ≥ 50 a SIFT ≥ 20, ALIKED ≥ 45 a SIFT ≥ 35, nebo SIFT ≥ 85. Ze všech hran vezme souvislé komponenty. Celé zvíře ve výřezu obvykle ukazuje břicho. [Článek, §3.4](https://ceur-ws.org/Vol-4283/paper327.pdf#page=11) · [Implementace fáze D](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/blob/4692cc1f97f8ae4cfd6eab0005432c10566244dd/src/stages/stage_d_texas_belly_graph.py)

Audit načetl obě zveřejněné matice z revize `4692cc1` a ověřil rozměr 274 × 274, pořadí `image_id` a cesty k obrázkům proti našim metadatům. Nad horním trojúhelníkem bez diagonály aplikoval tři pravidla a spočítal souvislé komponenty. Získal 94 přímých hran, 213 shluků a 100 neuspořádaných dvojic ve stejných shlucích. Naše predikce obsahuje 261 shluků a 14 dvojic. Všech 14 má i přímou hranu v grafu HSU Lab. Největší shluk HSU Lab má sedm snímků, náš tři. Rozdíl tvoří 86 dalších dvojic HSU Lab. [Vstupní matice a jejich metadata](https://github.com/hsucomputinglab/animalclef2026-species-specific-multistage-clustering/tree/4692cc1f97f8ae4cfd6eab0005432c10566244dd/precomputed/texas) · `../../experiments/competition/submission.csv`

Z těchto 86 dvojic má 82 v našem běhu na výřezu těla méně než 12 geometricky ověřených bodů. U zbylých čtyř vyšel kosinus skvrn pod prahem 0,50. Patří mezi ně 15286 / 15407 s naším kosinem 0,388, dříve vizuálně označená kvůli odlišné hustotě a poloze skvrn. HSU Lab u ní našel 432 shod ALIKED a 164 shod SIFT. Všechny tři dvojice ze shluku 15241 / 15437 / 15451 mají v grafu HSU Lab přímou hranu. Audit využívá zveřejněné shody a naše uložené výsledky. Skutečné identity ještěrů v kurzové sadě chybějí. [Náš geometrický audit](27_jesteri_lokalni_shody.md) · `../../outputs/lizard_local/pair_scores.csv` · `../../outputs/lizard_local/spot_agreement.csv`

První kandidát na vlastní pokus je přepočítat SIFT + LightGlue na maskovaném RGB výřezu celého zvířete a porovnat, kolik nových hran potvrdí společně s ALIKED. Další porovnání může změřit, jak kontrola skvrn a omezení řetězení mění graf při stejných deskriptorech. Tím lze zvlášť prověřit přínos výřezu, druhého lokálního deskriptoru a pravidla pro spojení.

## Finální shluky na stejných snímcích

Počet shluků jsme spočítali z našeho vyhodnoceného odevzdání 58529085 po jednotlivých datasetech. Pro HSU Lab uvádíme finální počty z tabulky 17. U rysů a mloků naše pipeline nejdříve zkouší přiřadit dotaz k identitě z trénovací galerie a shlukuje zbylé dotazy. HSU Lab sestavuje shluky nad celým testem ze skóre párů testovacích snímků. Rozdíl v počtu shluků ukazuje, jak odlišné skupiny vznikají. Správnost těchto skupin hodnotí ARI. `../../experiments/results/07_lizard_hsu_graph/submission_lizard_hsu_spots.csv` · [Článek, §2.1 a tabulka 17](https://ceur-ws.org/Vol-4283/paper327.pdf) · [Náš graf ještěrů](33_jesteri_hsu_sift_a_skvrny.md)

| Druh | Testovací snímky | Naše shluky | Shluky HSU Lab |
|---|---:|---:|---:|
| Rysi | 946 | 61 | 218 |
| Mloci | 689 | 569 | 452 |
| Mořské želvy | 500 | 188 | 143 |
| Ještěři | 274 | 248 | 213 |

U odevzdání 58532464 jsme později spočítali také shodu dvojic s finálním CSV ze zveřejněného repozitáře. Pro mloky a želvy má vydaný CSV jiné počty shluků než tabulka 17 článku. [Srovnání vydaného CSV s odevzdáním 58532464](34_hsu_lab_reprodukce_a_f.md#srovnání-odevzdaného-csv-s-vydaným-řešením-hsu-lab)
