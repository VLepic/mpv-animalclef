# Experiment 54, část 2 · Pravá skvrna za okem na horním snímku

Na 16 předem vylosovaných jedincích vzrostl počet zásahů z **9 na 13** (56,25 % → 81,25 %). Kombinovaný detektor opravil pět chyb a ztratil jeden původní zásah. Medián vzdálenosti středu se naopak zvýšil z 0,060 na 0,105 délky skvrny. Zásah znamená eukleidovskou vzdálenost středu nejvýše 0,25 ručně označené délky. `results.csv` · `metrics.json`

| Varianta | Známé, zásahy / 13 | Známé, medián chyby | Nové, zásahy / 16 | Nové, medián chyby |
|---|---:|---:|---:|---:|
| Exp52 | 9 | 0,069 | 9 | 0,060 |
| Pouze oblast hlavy | 10 | 0,052 | 10 | 0,060 |
| Pouze rozdělení pigmentu a robustní střed z teček | 12 | 0,078 | 13 | 0,090 |
| Obě změny | **13** | 0,071 | **13** | 0,105 |

**Známá regrese exp52.** Opakovaný výpočet původním detektorem reprodukoval všech 13 původních chyb vzdálenosti s tolerancí 0,000001 délky. Samotná změna hlavy opravila snímek 4720 (silný samostatný kandidát těsně za hranicí původního boxu). Robustní větev opravila 5098, 4488 a 4342. Obě změny dohromady zachovaly všech devět původních zásahů. Těchto 13 snímků sloužilo také k vývoji algoritmu. [Původní kontrola](../../salamander_gland/check_location.py) · [Převod značek z panelů zpět do snímku](reference.py) · `known_inspection.jpg`

**Nezávislá kontrola.** Opravy kombinované varianty jsou 4415, 4111, 4914, 5137 a 4754. Na 4645 změna výběru přesunula odhad na protilehlou skvrnu (chyba 0,011 → 1,615). Bez zásahu u obou metod zůstaly 4947 a 4478. Samotná robustní větev získala stejný počet zásahů jako kombinace, ale zachovala 4645 a minula 4061. Na kontrolním obrázku je tolerance zeleně, baseline červeným křížkem a kombinace tyrkysovým plusem. Křížek mimo detail lze dohledat v tabulce predikcí. `fresh_audit.jpg`

## Výběr a zaslepené anotace

Před vývojem a měřením jsme ve `../../salamander_unordered/split.csv` vybrali roli `eval` a orientaci `top` z metadat. Po vyloučení identit všech 13 známých horních snímků zbylo 134 fotografií 102 jedinců. NumPy `default_rng(54)` vylosoval 16 identit bez opakování a z každé jednu fotografii. V losu zůstaly všechny snímky včetně rozmazaných. [Skript losování](sample.py) · `sample.csv`

Po vývoji na známých 13 byl uložen `detector.sha256`. Teprve pak se prohlížely nové originální fotografie. Z `overview.jpg` byla ručně vybrána `focus.csv`. Panely využívají původní barevnou fotografii oříznutou podle těla, bez predikce skvrny i bez boxu hlavy. Podle směru čenichu byl označen střed a oba podélné konce anatomicky pravé skvrny. Každý detail má vlastní počátek na průsečíku pravítek. U 4947 a 4645 je kresba rozmazaná, u 4478 částečně přesvětlená. Obrys šel vyznačit u všech 16. `blind_1.jpg` · `blind_2.jpg` · `blind_3.jpg` · `blind_4.jpg`

Ruční značky byly zapsány a jejich obsah zafixován před prvním skórováním nových snímků. Délka je vzdálenost mezi oběma konci, střed byl označen samostatně. Inverzní transformace panelu převádí střed i délku do pixelů tělového výřezu před zmenšením v detektoru. Jde o jednu vizuální anotaci každé fotografie. `marks.csv` · `marks.sha256` · `references.csv` · [Vykreslení slepých panelů](blind.py)

## Výběr oblasti a přepočet příznaků

`locate(image_id)` použije finální detektor pro horní pohled. Pro boční fotografii volající předá `locate(image_id, "right")`, které využije exp52. [Implementace](detector.py) · [Původní extrakce a párové deskriptory](../../salamander_gland/local.py)

- **Hlava.** Při platném odhadu hlavy se znovu vybírá z kandidátů v boxu a jeho těsném okolí (vzdálenost k boxu po normalizaci šířkou a výškou ≤ 0,24). Pro SAM je minimum spolehlivosti 0,45. U odhadu z konce siluety rozhoduje podpora v obrazu, protože uložená spolehlivost patří dřívějšímu návrhu SAM. Pár potřebuje alespoň tři podporující póry na každé straně, samostatná skvrna alespoň šest. Příliš slabý pár může ustoupit jednotlivé skvrně. Při chybějícím či slabém boxu, nedostatku pórů nebo výrazně lepším globálním kandidátu se prohledává celé tělo s plynule slábnoucím bonusem za blízkost hlavy. Kombinace na nových snímcích použila 12 párů v oblasti hlavy, dvě samostatné skvrny v oblasti hlavy a dvakrát globální výběr.
- **Oddělení tečkované skvrny.** U rozměrných spojených komponent se zpřísní kontrast žluté vůči modrému kanálu. Morfologické otevření plného obrysu odděluje tenké pigmentové můstky. U každé vzniklé části se vyhledají tmavé póry a vyřadí slabé či okrajové body. V původním měřítku vyhraje bod s největší hustotou sousedních pórů. Při alespoň čtyřech pórech ve skupině se její konvexní obal rozšíří o lem a protne s obrysem skvrny. Medián souřadnic skupiny určí střed. U menší skupiny zůstane těžiště odděleného obrysu.
- **Deskriptor.** Ze získaného obrysu se nově počítají hlavní osy a rozpětí. Afinní mapa s novým středem určuje masku skvrny 112 × 112, souřadnice znovu nalezených teček, širší výřez pigmentu a šedotónový výřez 340 × 210 pro CLAHE a RootSIFT. Na všech 29 fotografiích se proti exp52 skutečně změnily obrys, rozpětí, tečky, obraz okolí, body SIFT i matice deskriptorů. Při zapnutí samotné změny hlavy se tyto příznaky změnily na 3/13 známých a 3/16 nových fotografií. Vyhodnocení porovnává obsah polí po nové extrakci z obrazů. [Měření](evaluate.py)

## Reprodukce

Z kořene projektu s dostupnými lokálními daty a prostředím projektu spusťte následující příkazy. Vyhodnocení kontroluje oba SHA-256, identitu losu, disjunktnost jedinců i shodu baseline s exp52.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python -m experiments.salamander_astra_checks.detector.sample
python -m experiments.salamander_astra_checks.detector.blind
python -m experiments.salamander_astra_checks.detector.blind --zoom
python -m experiments.salamander_astra_checks.detector.evaluate
python -m experiments.salamander_astra_checks.detector.verify
```

Poslední kontrola prochází místní odkazy, porovnává extrakci s oběma vypnutými změnami s exp52, simuluje slabý, posunutý a prázdný odhad hlavy a ověřuje rozhraní na geometrii i textuře jednoho páru shora a zprava (4028, 4032). [Ověřovací skript](verify.py)
