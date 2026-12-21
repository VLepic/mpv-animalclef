# AnimalCLEF: použité metody a výsledky

Stav dokumentace: **18. 11. 2026**. Čísla níže pocházejí z uložených metrik
projektu a z ověření přes Kaggle API. Experimenty
používají předtrénované modely; u rysů se MegaDescriptor také dotrénovává na
označených snímcích. Rozhodovací a clusteringové prahy vybírá pouze tuning.

Stručný samostatný záznam každé metody je v [přehledu záznamů](methods/README.md).
Veřejná skóre, ID odevzdání a hashe soutěžních CSV jsou v [ověřených výsledcích Kaggle](KAGGLE_RESULTS.md).

## 1. Úloha, data a metriky

Úkolem je seskupit testovací fotografie podle jedince. Některé snímky mají
odpovídající identitu v označené galerii, jiné představují nové jedince.
Výstup má sloupce `image_id,cluster`; ID a jejich pořadí musí odpovídat
`sample_submission.csv`. Názvy clusterů mají prefix příslušného datasetu.

| Dataset | Označený train | Soutěžní test |
|---|---:|---:|
| LynxID2025 | 2 957 | 946 |
| SalamanderID2025 | 1 388 | 689 |
| SeaTurtleID2022 | 8 729 | 500 |
| TexasHornedLizards | 0 | 274 |
| Celkem | 13 074 | 2 409 |

V dodaném soutěžním testu jsou identity prázdné. Vzorový submission určuje
formát a pořadí, neposkytuje pravdivé identity. Skutečné soutěžní skóre
získáme z Kaggle nebo proti samostatnému souboru pravdivých identit.

Použité metriky:

- **ARI** hodnotí shodu seskupení s pravdivými identitami a zohledňuje náhodnou
  shodu. Hodnota 1 znamená úplnou shodu; označení clusterů lze přejmenovat bez
  změny výsledku. Používáme [scikit-learn adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html).
- **1-NN přesnost známých dotazů** měří, zda nejpodobnější referenční obrázek
  patří stejnému jedinci. Počítá se pouze tam, kde pravdivá identita v galerii
  existuje. Tato metrika je oddělená od přijetí shody rozhodovacím prahem.
- **Recall@5 obrázků** měří přítomnost správné identity mezi pěti nejbližšími
  referenčními obrázky. Nejde o pět různých identit.
- Doplňkově ukládáme ROC AUC rozpoznání známého jedince, ARI nových jedinců
  a výsledky podle pohledu.

## 2. Lokální validace

Soutěžní test se nepoužívá pro volbu prahů. Z označeného train byl s pevným
seedem 2026 vytvořen uložený `split_manifest.csv`:

1. Přibližně 20 % identit každého označeného datasetu slouží jako nové identity
   pouze na ladicí části, dalších 20 % jako nové identity pouze na holdout.
   Tyto dvě skupiny identit jsou oddělené od galerie i od sebe.
2. Zbylé identity poskytují galerii a dotazy známých jedinců. Snímky stejného
   jedince ze stejného data a přesně shodné původní embeddingy zůstávají spolu.
   Dostupná data určují pořadí setkání; pozdější setkání slouží jako dotazy.
   Bez data se skupiny zamíchají s pevným seedem.
3. Prahy se vybírají pouze na `tuning`. Výsledky se potom měří na `holdout`.
   Při srovnávání čtyř variant mloků se split znovu negeneruje.

| Část mloků | Snímky | Použití |
|---|---:|---|
| Galerie | 560 | Referenční fotografie |
| Tuning | 438 | Volba prahů |
| Holdout | 390 | Srovnání metod |
| Soutěžní test | 689 | Export predikcí bez dostupného skóre |

Holdout obsahuje **113 známých a 277 nových dotazů**. SHA256 celého původního
split manifestu:

```text
edf26cc6651bdb208509f2cc702dd8ac1eb029a612e2cb2ec6cea5e1129c0d03
```

Opakované experimenty na tomto již používaném holdout mají průzkumný
charakter. Přesné duplicity embeddingů nekontrolují všechny možné podobné
série fotografií. Překryv soutěžních obrázků s předtrénováním autorů modelů
nebyl auditován.

## 3. Původní baseline: MegaDescriptor a nejbližší sousedé

[MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384)
převede celý RGB obrázek na vektor o 1536 rozměrech. Obrázek změníme na
384 × 384 a normalizujeme mean/std 0.5 podle explicitního příkladu model card.
Vektory L2 normalizujeme a porovnáváme cosine podobností.

Každý dataset má vlastní galerii. Porovnali jsme 1/3/5 nejbližších sousedů;
pro k > 1 se používá vážené hlasování s teplotou 0.07. Na tuning bylo ve všech
třech označených datasetech vybráno k = 1. Málo podobné dotazy odmítáme jako
nové a shlukujeme average-link metodou. Pro neoznačené ještěry se přenesl
medián prahů ostatních datasetů a modální k.

| Dataset | Holdout ARI | 1-NN známých | Recall@5 známých |
|---|---:|---:|---:|
| LynxID2025 | 0.1513 | 57.99 % | 78.61 % |
| SalamanderID2025 | 0.0991 | 0.88 % | 7.08 % |
| SeaTurtleID2022 | 0.8258 | 77.33 % | 81.63 % |

Globální lokální ARI: **0.4778**; průměr ARI přes tři datasety: **0.3587**.
Zdrojem je `../outputs/baseline/metrics.json`.

Původní baseline má na Kaggle veřejné ARI **0.17398** pod ID `58450810`.
Lokální holdout zahrnuje 2 748
želvích dotazů z celkem 4 196, zatímco soutěžní test má 500 želvích snímků
z 2 409 a navíc ještěry bez lokální ground truth. Výsledek závisí i na
velikostech identit a neznámých jedincích.

## 4. SAM 3.1 a izolace žlutého vzoru

Používáme detektor z autorizovaně staženého checkpointu
[facebook/sam3.1](https://huggingface.co/facebook/sam3.1), včetně jeho
správného tri-head backbone. Všechny detektorové váhy se načítají se
`strict=True`; video tracker se nealokuje. SAM 3.0 image builder se pro tento
checkpoint nehodí. Implementace vychází z [oficiálního SAM 3](https://github.com/facebookresearch/sam3).

Postup pro každý snímek:

1. SAM dostane text `salamander`; podle výsledku se zkouší `salamander head`
   nebo `animal`, případně vizuální rámeček odvozený z barevných indicií.
   Použije se modelová confidence a pokrytí žlutých pixelů, nikoli identita.
2. Pozadí mimo vybranou masku vyplníme přesně černě. Výřez zahrnuje tělo
   s okrajem 2.5 %. Výsledek je lossless PNG. Zdejší srovnání proto měří
   společný účinek odstranění pozadí a ořezu.
3. Uvnitř masky izolujeme žluté oblasti: LAB b kanál, Otsu práh ze zmenšené
   vnitřní masky, minimální práh 135, kontrola saturace a malé morfologické
   čištění. Binární vzor má stejné souřadnice a ořez jako RGB varianta.
4. Dodatečné zarovnání orientace v tomto experimentu nepoužíváme.

Segmentace proběhla pro **2 077 snímků**, s **0 návraty k původnímu rámci**.
Samostatná kontrola všech souborů ověřila původní SHA256 fotografií,
zachování pixelů uvnitř masky, přesně černé pozadí a zarovnání binárního vzoru.
Bez anotovaných pravdivých masek neměříme IoU ani dokonalost ohraničení;
modelová confidence takové měření nenahrazuje.



## 5. Co jsou SuperPoint a LightGlue

[SuperPoint](https://arxiv.org/abs/1712.07629) je předtrénovaná neuronová síť,
která vyhledá výrazné body v obrázku a pro okolí každého vytvoří číselný popis,
descriptor. V naší úloze mohou tyto body ležet například u hran a rohů skvrn.
Model jsme nepřetrénovávali na mloky.

[LightGlue](https://github.com/cvg/LightGlue) je naučený matcher: dostane body
a descriptory dvou snímků a hledá jejich korespondence, včetně jistoty shod.
Identitu potom určuje naše porovnání s galerií a clustering. Množství
spolehlivých lokálních shod je zde měřením podobnosti fotografií.

Konfigurace experimentu:

- delší strana vstupu 1024 px, zachování poměru stran;
- nejvýše 256 bodů SuperPoint na obrázek;
- všech 9 vrstev LightGlue, vypnuté adaptivní prořezávání;
- float16 výpočet s float32 normalizací přiřazení;
- podobnost = počet vzájemných shod s jistotou alespoň 0.65;
- padding bodů je vyřazen z attention i z normalizace při přiřazování;
- nula shod nepřináší náhodný úspěch při shodném skóre;
- porovnání proti celé galerii, bez předvýběru MegaDescriptorem.

Na každou lokální validační variantu připadá **635 238 párů**: query–gallery
a potřebné query–query páry zvlášť pro tuning a holdout. Dávkovaný výpočet je
kontrolován proti oficiální implementaci LightGlue.

Podobný postup pro mloky, včetně odstranění pozadí, LAB extrakce a lokálního
porovnávání, popisuje [preprint Yesharim et al.](https://arxiv.org/html/2611.01601v1).
Jeho protokol a výběr pohledů se liší od našeho; publikované skóre nepřebíráme
jako výsledek tohoto projektu.

## 6. Srovnání čtyř variant na stejné validaci mloků

| Varianta | Vstup a porovnání | ARI | 1-NN známých | Recall@5 známých |
|---|---|---:|---:|---:|
| A | Původní RGB + MegaDescriptor | 0.0991 | 0.88 % | 7.08 % |
| B | SAM RGB na černé + MegaDescriptor | 0.1026 | 1.77 % | 9.73 % |
| C | SAM RGB na černé + SuperPoint/LightGlue | 0.3927 | 32.74 % | 38.05 % |
| **D** | **Žlutý vzor + SuperPoint/LightGlue** | **0.4891** | **38.94 %** | **39.82 %** |



U všech variant používáme 1-NN a stejné reference/dotazy. Prahy byly vybrány
pouze na tuning; A numericky reprodukuje původní baseline.

| Varianta | Práh přijetí známé identity | Práh average-link clusteringu | Jednotky |
|---|---:|---:|---|
| A | 0.85 | 0.75 | Cosine podobnost |
| B | 0.80 | 0.70 | Cosine podobnost |
| C | 257 | 24 | Počet lokálních shod |
| D | 48 | 24 | Počet lokálních shod |

Práh C = 257 převyšuje maximálních 256 shod, takže výsledné přiřazení C
používá samostatný clustering dotazů. ARI hodnotí seskupení, a může proto
preferovat tento postup. Uvedená 1-NN přesnost nadále samostatně měří
identifikaci proti galerii.

Samotné odstranění pozadí pomohlo MegaDescriptoru jen málo. Nejlepší
z naměřených variant je D. Přínos nelze automaticky převést na globální
Kaggle skóre; zde měříme pouze mloky.

### Vliv pohledu

Ze 113 známých holdout dotazů má 71 v galerii stejný pohled na stejného
jedince. U tohoto podvýběru je 1-NN přesnost D **61.97 %**. U zbývajících
42 nebyla v tomto běhu žádná správná první shoda.

| Pohled, varianta D | Dotazy | Známé dotazy | 1-NN známých | ARI daného podvýběru |
|---|---:|---:|---:|---:|
| Right | 230 | 87 | 31.03 % | 0.7022 |
| Top | 160 | 26 | 65.38 % | 0.7958 |

ARI podvýběrů není skóre jiného natrénovaného modelu. Výběr pohledu mění
hodnocené páry a strukturu identit. Segmentace nedoplní neviditelné skvrny;
další práce se může zaměřit na propojení pohledů, zarovnání a jemnější vzory.
Jejich přínos zatím změřený není.

## 7. Nový kombinovaný submission

Soubor `../outputs/salamander_ablation/submission.csv`
obsahuje **2 409 řádků**:

- **689 mloků:** varianta D, původní naladěné prahy 48 / 24 bez přeladění na test;
- **1 720 ostatních snímků:** přesné původní hodnoty clusterů z baseline.

Pro finální inferenci vracíme do galerie všech **1 388 označených snímků
mloků**. Počítáme 956 332 test–train a 237 016 test–test párů, dohromady
**1 193 348**. Výstup má u mloků 569 clusterů a 243 přijatých známých shod.
Tyto počty nejsou měřením správnosti, testovací identity jsou skryté.

Původní baseline zůstala zachovaná. Kontrola CSV ověřuje přesné pokrytí,
unikátní ID, původní pořadí, prefixy a shodu všech ostatních datasetů.
Veřejné Kaggle ARI celého kombinovaného submission je **0.27383**, tedy
**+0.09985** proti původním 0.17398. API potvrdilo ID `58467820`.
[Ověřené výsledky Kaggle](KAGGLE_RESULTS.md)

| Artefakt | SHA256 |
|---|---|
| Původní baseline CSV | `2ff1fd7da1480e670c8f6321d7229ae630fb94d1b317f50bc145a32e309b88fc` |
| Nový kombinovaný CSV | `ea3f295133f83fc450e554cb199d928c9a975d9c461ea83ee338034e3b421f26` |

Úplný audit exportu a parametry jsou v
`../outputs/salamander_ablation/submission_manifest.json`.
Při zaznamenání nového Kaggle skóre k němu přiřaď SHA256 CSV a identifikátor
submission; samotný název `submission.csv` nerozlišuje jednotlivé experimenty.

## 8. Reprodukce, verze a výstupy

Výpočty proběhly na RTX 5070 Ti. Hlavní prostředí používá Python 3.12.3,
PyTorch 2.11.0 + cu128, CUDA runtime 12.8 a timm 1.0.31. SAM má oddělené
prostředí s NumPy 1.26.4 a OpenCV 4.11; sdílí PyTorch z hlavního prostředí,
které nadále používá NumPy 2 a OpenCV 5.

| Součást | Připnutá verze / revize |
|---|---|
| MegaDescriptor-L-384 | `33b3c6f4ee0c386a4126cc3dcd23843920613fa1` |
| SAM 3 kód | `eef6839bcfc3458dd52ea80535dc6bd62aea86b1` |
| SAM 3.1 checkpoint SHA256 | `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6` |
| LightGlue/SuperPoint kód | `5a650c444718caffc2669dc0094cde908f42dd73` |

```bash
cd /workspace

# Původní baseline; při opakování využije embedding cache.
python tools/run_baseline.py run --data-root /data/animal-clef-26-zcu-fav

# Příprava SAM/LightGlue při novém nasazení prostředí.
python tools/setup_salamander.py
# Autorizovaně stažené váhy: /workspace/models/sam3.1_multiplex.pt

# Čtyři varianty na původním validačním rozdělení.
python tools/run_salamander_ablation.py --batch-size 32
python tools/check_salamander_masks.py

# Nový CSV, ostatní datasety z původní baseline.
python tools/generate_salamander_submission.py --batch-size 32

# Kontrola kontraktu metrik, maskování a exportu.
python -m pytest -q tests/test_baseline.py tests/test_salamander.py tests/test_salamander_submission.py
```

Ověření původní baseline a mloků: 12 testů baseline/ablation a 4 testy exportu prošly,
stejně jako pixelová kontrola všech masek. Původní část notebooku byla vykonána
všemi 9 kódovými buňkami bez chyby.

Další artefakty:

- [Notebook s vykonanými výstupy](../notebooks/01_megadescriptor_baseline.ipynb)
- Původní report
- Report čtyř variant
- `../outputs/salamander_ablation/metrics.json`
- `../outputs/salamander_ablation/comparison.csv`
- `../outputs/salamander_ablation/mask_integrity.json`
- `../outputs/salamander_ablation/competition_inference/salamander_predictions.csv`

Cache uchovává masky, embeddingy a párové shody a umožňuje pokračovat po
přerušení. Obsah původních obrázků se nemění. Při dalších experimentech
zaznamenej změnu vstupu, rozdělení, parametrů a hash výsledného CSV; vyhni se
opakovanému výběru modelu podle téhož holdout bez další nezávislé kontroly.

<!-- animal-sam-comparison -->
## 9. Rysi a želvy: SAM 3.1 na černém pozadí

Stejný model i původní zmrazená validace. První SAM varianta zachovává původní parametry; druhá ladí k a prahy pouze na původním tuning.

| Zvířata | Původní ARI | SAM, původní parametry | SAM, laděné parametry | Změna |
|---|---:|---:|---:|---:|
| Rysi | 0.151330 | 0.154797 | 0.163492 | +0.012162 |
| Mořské želvy | 0.825775 | 0.782537 | 0.782537 | -0.043238 |

U kontrolovaných originálů rysů už bylo černé pozadí součástí dodaných dat. SAM je znovu maskuje a ořezává. U obou druhů se současně mění maska a ořez s okrajem 2.5 %. Nenalezené masky se nahrazují celým původním snímkem a zůstávají ve skórování.

Původní kontrola reprodukuje dřívější ARI. Pixelová kontrola všech zdrojů, masek a výřezů prošla; anotované segmentační IoU nemáme. Toto není nové Kaggle skóre. Holdout už byl používán, proto jde o průzkumné srovnání.

Krátké záznamy: [rysi](methods/12_rysi_sam31_megadescriptor.md), [želvy](methods/13_zelvy_sam31_megadescriptor.md). Čísla i příklady jsou také ve vykonaném notebooku.

```bash
python tools/run_animal_ablation.py
python tools/finalize_animal_ablation.py
```

Nové ověření: 19 testů prošlo. Notebook obsahuje 12 vykonaných kódových buněk bez chyby; historické buňky a jejich výstupy jsou zachované. Kontrola všech 13 132 masek i přesného pokrytí holdoutu prošla. Dosavadní submission soubory a split zůstaly shodné podle SHA256.

Diagnostika rychlosti je v [záznamu výkonu](PERFORMANCE.md).

<!-- lynx-finetune -->
## 10. Rysi: fine-tuning MegaDescriptoru

Poslední dva bloky a LayerNorm se dotrénovaly pouze na 1256 snímcích / 47 identitách galerie; 643 tuning obrázků vybralo epochu 3 a prahy. Holdout se vyhodnotil až poté.

Kontrola SAM + MD: ARI **0.163492**. Fine-tuned MD: ARI **0.176344**, změna **+0.012852**. Tuning vybral variantu `finetuned`. Jedna seed a již používaný holdout znamenají průzkumný výsledek, nikoli nezávislý test.

Ostatní datasety zachovávají dosavadní nejlepší metody. Původní submission soubory zůstávají stejné. [Krátký záznam](methods/14_rysi_finetune_megadescriptor.md) a report.

Po uzavření validace byl samostatný finální encoder dotrénován na všech 2957 označených snímcích / 77 jedincích po pevně 3 epochy. Jeho vlastní holdout skóre se neuvádí. Validační checkpoint zůstává zachovaný odděleně.

<!-- lynx-ft-verification -->
Ověření fine-tuningu: 25 jedinečných testů prošlo. Notebook má 15 vykonaných kódových buněk bez chyby a historické buňky zůstaly zachované. Ověřeno obnovení checkpointu včetně optimizeru a načtení obou encoderů pro inferenci v novém procesu. Zamražené váhy i dosavadní submission soubory zůstaly shodné podle hashů.

<!-- lynx-wildfusion-start -->
## 11. WildFusion pro rysy

Na stejném holdoutu dosáhl nový kandidát ARI **0.256092**, změna proti dosavadnímu mírnému fine-tuningu **+0.079748**. Výběr podle tuning: `wildfusion`. Ostatní datasety a předchozí submission zůstaly stejné.

[Samostatný záznam metody 15](methods/15_rysi_wildfusion.md). Výsledky, ukázky i parametry jsou také ve vykonaném notebooku.
<!-- lynx-wildfusion-end -->

<!-- lynx-strong-start -->
## 12. Silnější augmentace pro rysy

Na stejném holdoutu dosáhl nový kandidát ARI **0.164017**, změna proti dosavadnímu mírnému fine-tuningu **-0.012327**. Výběr podle tuning: `finetuned`. Ostatní datasety a předchozí submission zůstaly stejné.

[Samostatný záznam metody 16](methods/16_rysi_silnejsi_augmentace.md). Výsledky, ukázky i parametry jsou také ve vykonaném notebooku.
<!-- lynx-strong-end -->

<!-- lynx-wildfusion-submission -->
## 13. Nový submission s WildFusion pro rysy

`outputs/lynx_wildfusion/submission.csv` kombinuje WildFusion pro 946 rysů
s dosavadními nejlepšími metodami ostatních datasetů. Finální encoder je
dotrénovaný na všech 2957 označených rysech, galerie obsahuje celý train.
Kalibrace a prahy z metody 15 zůstávají pevné; testovací identity se nepoužívají.
Všech 1463 ostatních řádků se přebírá beze změny ze submission se skóre 0.27383.

[Záznam nové verze CSV](methods/17_submission_wildfusion_rysi.md) obsahuje
provenienci a odkaz na audit. U finálního encoderu se neuvádí vlastní holdout
skóre. Celý kombinovaný submission má veřejné Kaggle ARI **0.36236**, tedy
**+0.08853** proti předchozím 0.27383. API potvrdilo ID `58482708`.
[Ověřené výsledky Kaggle](KAGGLE_RESULTS.md)

<!-- lynx-lightglue-start -->
## 14. Rysi: fine-tuning LightGlue

Zamražený ALIKED a MegaDescriptor; poslední tři bloky LightGlue se učí ze syntetických geometrických dvojic původní galerie. Nejlepší dotrénovaná epocha 2 podle tuning má na stejném holdoutu ARI **0.279185**, změna **+0.023093** proti současnému WildFusion. Výběr podle tuning: `finetuned`. Ostatní datasety i submission se skóre 0.36236 zůstaly stejné.

[Záznam metody 18](methods/18_rysi_lightglue_finetune.md). Výsledky a ukázky jsou také v notebooku.
<!-- lynx-lightglue-end -->

<!-- salamander-wildfusion-start -->
## 15. WildFusion pro mloky

Fúze vybraná na ladicí sadě dosáhla na stejném holdoutu ARI **0.482836** proti **0.489104** u původní varianty D. Pro soutěžní predikci má podle tohoto měření přednost současná varianta D. [Záznam metody 19](methods/19_mloci_wildfusion.md).
<!-- salamander-wildfusion-end -->

## 16. Projekce DINOv2 pro mloky

Lineární projekce nad zamraženým DINOv2 se učila ze 190 dvojic stejného jedince z různých pohledů v trénovací galerii. Na původním holdoutu dosáhla s metodou D ARI **0.481657** proti **0.489104** u samotné metody D. Projekce přidala jedno chybné sloučení shluků a žádnou novou správnou dvojici shora–zprava. [Záznam metody 21](methods/21_mloci_dinov2_mezi_pohledy.md)

## 17. Qwen3-VL jako reranker pro mloky

Qwen3-VL-Reranker-2B hodnotil dvojice celých SAM výřezů z opačných pohledů. Na stejných 5 443 kandidátech na holdoutu měl s metodou D ARI **0.488265** v základní podobě a **0.485766** po LoRA. Metoda D dosáhla **0.489104**. LoRA přidala čtyři chybné a nula správných dvojic. Pilot se vešel do 6 243 MiB paměti alokované PyTorchem. [Záznam metody 23](methods/23_mloci_qwen_vlm_reranker.md)

## 18. Vlastní párový transformer pro mloky

Transformer s 133 825 parametry se učil porovnávat lokální body zamraženého SuperPointu. Ohodnocení všech přípustných dvojic pokrylo 196 ze 201 chybějících shod shora–zprava. Na holdoutu dosáhlo ARI **0.486596** proti **0.489104** u D a nepřidalo správné dvojice. Deterministické opakování reprodukovalo checkpoint i metriky. [Záznam metody 24](methods/24_mloci_vlastni_transformer.md)

## 19. Vyhodnocení experimentů a pořadí další práce

Dotrénovaný LightGlue u rysů na holdoutu přidal 815 správně spojených dvojic a ubral 763 chybných proti odevzdané metodě. V nejlepším soutěžním CSV připadá na 274 ještěrů 14 512 ze všech 30 461 dvojic označených za stejného jedince. U mloků přidala segmentovaná RGB varianta C proti D ve svých hotových shlucích jedinou správnou a 26 chybných dvojic. Doporučené pořadí zahrnuje samostatné ověření rysů po schválení, zero-shot lokální shody břicha u ještěrů a kombinaci celého těla s detailem hlavy u mloků. [Revize a podklady](methods/25_rekapitulace_a_priority.md)

## 20. Kaggle s dotrénovaným LightGlue pro rysy

Odevzdání 58514080 dosáhlo veřejného ARI **0,35738**. Změna pouze rysí větve snížila skóre o **0,00498**. Nejlepším ověřeným odevzdáním zůstává 58482708 s ARI **0,36236**. [Výsledek a ověření CSV](methods/26_submission_rysi_dotrenovany_lightglue.md)

## 21. Lokální shody ještěrů a detail hlavy mloků

U ještěrů prošlo geometrií a kontrolou registrované kresby 13 hran z 37 401. Complete linkage vybralo 12 dvojic, pět jich bylo vůči MegaDescriptoru nových. [Lokální shody ještěrů](methods/27_jesteri_lokalni_shody.md)

U mloků dosáhla kombinace hlavy a dotrénovaného LightGlue holdout ARI 0,485001. Dotrénovaná varianta s celým tělem dosáhla 0,489138 a původní metoda D 0,489104. Soutěžní export použil pro mloky D. [Hlava a dotrénování](methods/28_mloci_hlava_a_lightglue.md)

## 22. Kaggle s lokálními shodami ještěrů

Odevzdání 58521685 dosáhlo veřejného ARI **0,41899**. Změna právě 274 ještěřích řádků zvýšila veřejné skóre o **0,05663** proti 58482708. [Záznam odevzdání](methods/29_submission_jesteri_lokalni_shody.md)

## 23. Kaggle s grafem vzájemných sousedů pro rysy

Odevzdání 58527761 spojilo [srovnávací pokusy 03 a 06](../experiments/COMPARISONS.md). Graf vzájemných sousedů změnil seskupení rysů a registrace přes třetí snímek spojila trojici ještěrů. Veřejné ARI dosáhlo **0,43898**, tedy **+0,01999** proti 58521685. [Záznam a ověření odevzdání](methods/30_submission_graf_rysi_registrace_jesteri.md)
