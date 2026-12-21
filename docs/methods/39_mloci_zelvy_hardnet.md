# 39 – HardNet na mlocích a mořských želvách

24. 11. 2026. Přenesli jsme předtrénovaný deskriptor HardNet Liberty na mloky a mořské želvy. U každého druhu měříme ARI všech 384 fotek zavedeného holdoutu. Výchozí mločí shluky zahrnují náš dřívější zásah podle žlutých skvrn, želví shluky jsou z finální fáze HSU používané v odevzdání 58823156. [Výchozí mločí větev](../../experiments/spot_segmentation/HSU_SPOT_EVIDENCE.md) · [Rysí experiment 37](37_rysi_sift_hardnet.md) · [Ještěří experiment 38](38_jesteri_hardnet.md)

## Postup a validace

Každá fotka se známým pohledem navrhne až 12 nejbližších fotek přesně stejného pohledu podle kosinové podobnosti uložených embeddingů MiewID. Bereme sjednocení obou směrů. Pro kontrolu uvnitř původních shluků přidáváme všechny ostatní dvojice se stejným známým pohledem. Větve LightGlue a HardNet mají společné kandidáty. Chybějící maska nebo nedostatek bodů dává nulové bodové skóre. ARI počítáme i z fotek, které žádnou novou vazbu nenavrhly.

Na výřezu SAM se stranou nejvýše 512 px vybíráme až 192 bodů SIFT uvnitř masky. Pro každé měřítko čte HardNet výřez 32 × 32 px o šířce 6× nebo 10× velikosti bodu. Ponecháváme vzájemné nejbližší popisy s poměrem vzdáleností pod 0,85. Geometrická kontrola připouští odchylku 5 px a vyžaduje pokrytí aspoň tří buněk po 32 px v obou fotkách. Při porovnání s hlavní rysí variantou používáme součet log(1 + počet shod LightGlue) a 0,25 × log(1 + prostorové skóre HardNetu). LightGlue pracuje s celosnímkovými body HSU. [Implementace](../../experiments/salamander_turtle_patches/run.py)

Pro každou variantu a druh volíme nejnižší práh přísně nad maximem u párů různých jedinců na ladicí sadě. Prahy tedy povolují nula chybných přímých spojů **na ladění**. Na holdoutu procházíme kandidáty podle skóre a v jednom průchodu spojíme každý původní shluk nejvýše jednou. HardNet používá zmrazené obecné váhy. Pro nastavení prahů jsme z galerie vyloučili všechny identity holdoutu. Starší galerijní MiewID používáme beze změny. U želv jsme na ladění vybrali nejvýše osm fotek jedné identity až do 384 snímků, seed 39.

Samostatně ověřujeme pravidlo z ještěřího experimentu. Po registraci počítáme u mloka souhlas masek žlutých skvrn, u želvy souhlas tmavé kresby zvýrazněné rozdílem dvou rozostření uvnitř masky těla. Pro přidání musí souhlasit obě měřítka při nejméně 50% překryvu, s kosinem alespoň 0,50 a bodovým skóre alespoň 4 / 6. Pro vyřazení přímé vazby požadujeme skóre alespoň 6 / 8 a kosinus pod 0,42 v obou měřítkách. Při chybějícím důkazu zůstává původní vazba zachována. Po odebrání sporných vazeb tvoří skupiny souvislé komponenty. Při jejich slučování musí kontrolou projít všechny dvojice přes hranici obou skupin. Tento test pracuje s původními shluky obou druhů, jejichž vnitřní vazby inicializujeme úplným grafem.

## Výsledky

Ladění mloků obsahuje 309 fotek 258 jedinců a 2 670 kandidátních dvojic, z toho 48 stejného jedince. Ladění želv obsahuje 384 fotek 64 jedinců a 2 623 dvojic, z toho 270 pozitivních. Na holdoutu mělo použitelné body 383 z 384 mloků a 359 z 384 želvích snímků. U mloků zahrnul užší výběr 3 369 dvojic, z toho 118 pozitivních. U želv to bylo 2 968, z toho 800 pozitivních. Celkem má holdout 208 identit mloků a 37 identit želv. U želvího ladicího snímku 9781 vrátil celosnímkový SIFT prázdný výsledek. Upravili jsme reprezentaci prázdných bodů a deskriptorů, ponechali snímek v datech a na konstantním obrázku ověřili tvary výstupů 0 × 2 a 0 × 128. `../../experiments/salamander_turtle_patches/run/verification.json`

Počty ve sloupcích „přidáno“ označují správné / chybné spoluzařazené dvojice po sloučení celých shluků. V posledním řádku byla navíc u mloků odebrána jedna správná dvojice.

| Dodatečné pravidlo | Mločí ARI | Mloci, přidáno | Želví ARI | Želvy, přidáno |
|---|---:|---:|---:|---:|
| Výchozí shluky | 0,46317 | 0 / 0 | 0,57724 | 0 / 0 |
| LightGlue | 0,46317 | 0 / 0 | 0,68052 | 362 / 0 |
| HardNet 6× | 0,46772 | 9 / 22 | **0,70225** | **445 / 0** |
| HardNet 10× | **0,48190** | **9 / 0** | 0,67839 | 354 / 0 |
| LightGlue + HardNet 6× | 0,46317 | 0 / 0 | 0,68052 | 362 / 0 |
| LightGlue + HardNet 10× | 0,46317 | 0 / 0 | 0,68052 | 362 / 0 |
| Kontrola kresby, samostatné veto i veto se slučováním | 0,46106 | 0 / 0 | 0,57724 | 0 / 0 |

U mloků byly všechny nové správné páry varianty 10× výsledkem jediného spojení dvou trojic mloka 36 z různých dnů. Počet shluků klesl z 227 na 226. U želv spojila varianta 6× šest dvojic shluků (72 → 66). Nových 445 správných dvojic patřilo čtyřem želvám a 350 spojovalo fotky z různých dnů. Na želvy t213 a t242 připadlo 288 dvojic. Po vyřazení obou identit z hotových predikcí se ARI na zbylých 298 fotkách zvedlo z 0,82959 na 0,90106. `../../experiments/salamander_turtle_patches/run/SalamanderID2025/partitions.csv` · `../../experiments/salamander_turtle_patches/run/SeaTurtleID2022/partitions.csv`

Fúze LightGlue + HardNet 10× zlepšila párovou average precision z 0,9031 na 0,9205 u mloků a z 0,8752 na 0,8818 u želv. Při přísných prazích však nepřidala žádné spojení navíc oproti samostatnému LightGlue. Zajímavé pro další ověření je proto použít samotné prostorové skóre HardNetu jako další průchod nad hotovými shluky. Prah u nejlepší mločí varianty odpovídá nejméně sedmi bodům skóre, u nejlepší želví varianty pěti. `../../experiments/salamander_turtle_patches/run/SalamanderID2025/metrics.json` · `../../experiments/salamander_turtle_patches/run/SeaTurtleID2022/metrics.json`

S rysí větví odevzdání 58823156 stouplo souhrnné lokální ARI na 1 152 označených fotkách z **0,45651 na 0,48515** při použití mločí varianty 10× a želví varianty 6×. Obě velikosti jsme vybrali podle tohoto holdoutu, takže jde o průzkumný výsledek. Želví přínos porovnáváme s aktuální soutěžní větví. V dřívějším experimentu 36 dosáhlo doplnění želvích spojů podle MegaDescriptoru na stejném výběru vyššího ARI 0,83063. Kombinaci obou druhů jsme na Kaggle nehodnotili. [Experiment 36](36_moznosti_nad_060411.md)

## Soutěžní ověření samotné želví větve

Odevzdání **58823759** získalo veřejné ARI **0,60873**, zlepšení o **0,00189** proti 58823156. U všech 500 soutěžních fotek želv chyběl údaj o pohledu. Původní filtr tak vytvořil kopii základního CSV. Pro odeslanou variantu jsme vybírali 12 nejbližších fotek podle MiewID napříč pohledy. Stejné omezení dat jsme nasimulovali při ladění (2 871 dvojic) i na holdoutu (3 019 dvojic). Práh zůstal na nejméně pěti bodech a na holdoutu vyšly totožné dvojice uvnitř výsledných shluků jako s anotovaným pohledem. Želví ARI tak zůstalo 0,70225.

Z 500 soutěžních fotek poskytlo 481 lokální deskriptory. Po vyhodnocení 3 901 kandidátních dvojic klesl počet želvích shluků ze 191 na 185. Změnilo se sedm řádků a přibylo osm spoluzařazených dvojic. Zbývajících 1 909 řádků ostatních druhů jsme porovnali s výchozím CSV. Ověřili jsme pořadí všech 2 409 ID, prázdnou poznámku a SHA256 zpětně staženého souboru. [Export](../../experiments/salamander_turtle_patches/export_turtle.py) · `../../experiments/salamander_turtle_patches/run/competition_turtle/submission_turtle_hardnet6.csv` · [Výsledek Kaggle](../../experiments/salamander_turtle_patches/run/competition_turtle/kaggle_result.json)

## Opakování

```bash
cd /workspace
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.salamander_turtle_patches.run
python -m experiments.salamander_turtle_patches.verify
python -m experiments.salamander_turtle_patches.export_turtle
```
