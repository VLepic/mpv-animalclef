# 31 – Rešerše lokálních shod, tréninku a metadat

EarthToolsMaker upravuje vstupní obraz a skóre shod. SCL mění trénink obrazového enkodéru. MetaWild přidává ke snímku údaje o podmínkách pořízení. CARE využívá textové prototypy jako trénovací signál pro obrazový enkodér.

## EarthToolsMaker

Pro medvědy detekují a vyřezávají obličej a trénují globální embedding. V jejich srovnání vyšel nejlépe ConvNeXt-Large s ArcFace. Pstruží demo nejprve odhadne polohu anatomických bodů, podle ploutví otočí rybu a poté ji segmentuje a ořízne. Pro párování používá ALIKED s maximem 1 024 bodů a LightGlue. [Medvědí metric learning](https://www.earthtoolsmaker.org/posts/bear-identification-with-metric-learning-guide/) · [Příprava fotek](https://www.earthtoolsmaker.org/posts/how-to-prepare-data-for-identification/) · [Konfigurace veřejného dema](https://huggingface.co/spaces/earthtoolsmaker/trout-reID/resolve/main/app.py)

V kódu dema je párovým skóre Wassersteinova vzdálenost skóre LightGlue od samých nul. Pro nezáporná skóre je to aritmetický průměr všech hodnot včetně nul. Pro metodu D u mloků je přímo srovnatelným pokusem nahradit počet shod nad 0,65 symetrickým průměrem skóre v obou směrech na stejných SuperPoint deskriptorech. Samostatný pokus může ověřit narovnání osy hlava–ocas uvnitř jednoho pohledu. Snímky z různých pohledů mohou zachycovat jiné skvrny. [Výpočet skóre dema](https://huggingface.co/spaces/earthtoolsmaker/trout-reID/resolve/main/utils.py) · [Naše metoda D](05_D_spots_superpoint_lightglue.md) · [Rozbor pohledů](20_mloci_analyza_pohledu.md)

## ECCV 2026, Semantic Consistency Learning

FDSNorm pracuje s mapou patch tokenů uvnitř ViT. Podle podobnosti s CLS tokenem vytvoří měkkou masku popředí a po Fourierově transformaci zvlášť upraví amplitudu popředí a pozadí. Fázi ponechá pro zachování struktury. CNM během tréninku hledá sousední embeddingy ve frontě generované sítí s exponenciálně průměrovanými váhami. Mezi různými druhy vyžaduje vzájemné sousedství. Náš graf pro rysy využívá příbuznou myšlenku až při shlukování snímků jednoho druhu. [Článek z ECCV](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/12779.pdf) · [Text článku](https://arxiv.org/html/2609.09705v1) · [Náš graf pro rysy](30_submission_graf_rysi_registrace_jesteri.md)

Na SeaTurtleID2022 autoři uvádějí 58,8 % Rank-1 a 10,0 % mAP proti 45,3 % a 6,9 % u jejich reimplementace MegaDescriptoru. Jejich protokol hodnotí pořadí referencí v galerii. Naše soutěžní ARI hodnotí seskupení podle identity. Repozitář má tréninkový kód a konfigurace. V repozitáři ani v jeho sekci Releases jsem nenašel výsledný checkpoint SCL. Výchozí cesta v dokumentaci vede k inicializaci ViT z ImageNetu. [Tabulka 3](https://arxiv.org/html/2609.09705v1) · [Repozitář SCL](https://github.com/Kemalau/ECCV-26-SCL)

## arXiv, MetaWild a Meta-Feature Adapter

MetaWild obsahuje 20 890 snímků šesti druhů. Autoři převádějí teplotu, den nebo noc a směr hlavy na text. Metoda MFA pomocí cross-attention a naučené váhy přidá relevantní textové rysy k obrazovému embeddingu. V tabulce 2 mají tučňáci v ReID-AW po přidání MFA mAP 55,3 % proti obrazovým 48,8 %. [Článek MetaWild](https://arxiv.org/html/2609.34094v2)

V našem soutěžním `metadata.csv` chybí teplota a čas dne. Všechny vyplněné hodnoty data obsahují jen kalendářní den. Níže je pokrytí soutěžních snímků. Ve [srovnávacím pokusu 01](../../experiments/COMPARISONS.md#01--kalibrace-podle-pohledu-u-mloků) jsme směr snímku u mloků použili při výpočtu párového skóre. Izotonická kalibrace podle pohledu tehdy snížila holdout ARI z 0,489104 na 0,479444.

| Druh | Snímky | Datum vyplněné | Orientace vyplněná |
|---|---:|---:|---:|
| Rysi | 946 | 0 | 946 |
| Mloci | 689 | 689 | 689 |
| Mořské želvy | 500 | 500 | 0 |
| Ještěři | 274 | 0 | 0 |

## WACV 2026, CARE

CARE trénuje CLIP ve dvou fázích. Nejprve při zamražených enkodérech obrazu a textu učí dvouvrstvou síť vytvořit z obrazového embeddingu čtyři vektory vložené do textového promptu. Průměr textových embeddingů všech trénovacích fotek jedince potom tvoří jeho prototyp. V druhé fázi se dotrénuje obrazový ViT-B/16 pomocí klasifikace identity, triplet loss a kontrastivní ztráty vůči textovým prototypům. Galerii lze při vyhledávání porovnávat pomocí dotrénovaných obrazových embeddingů. MetaWild cituje CARE jako související práci a pod názvem ReID-AW testuje model z práce Jiao et al. [Článek CARE, obr. 4 a §4–5](https://openaccess.thecvf.com/content/WACV2026/papers/Wu_Overcoming_Fine-Grained_Visual_Challenges_in_Animal_Re-Identification_via_Semantic_Feature_WACV_2026_paper.pdf) · [MetaWild, tabulky 2–3 a bibliografie](https://arxiv.org/html/2609.34094v2)

Na osmi hodnocených sadách CARE zvyšuje mAP proti běžnému fine-tuningu CLIPu. U lvů vyšel mAP 40,3 % proti 21,6 % u CLIP-FT a 32,2 % u AdaFreq. Samotná ztráta vůči textovým prototypům u lvů změnila mAP z 40,4 % na 40,3 %, u tygrů z 53,0 % na 56,8 %. Jde o vyhledávání v galerii mimo naše čtyři datasety. Veřejný repozitář nabízí kód aplikace a uvádí váhy modelu na vyžádání. [Tabulky 1 a 4](https://openaccess.thecvf.com/content/WACV2026/papers/Wu_Overcoming_Fine-Grained_Visual_Challenges_in_Animal_Re-Identification_via_Semantic_Feature_WACV_2026_paper.pdf#page=7) · [CARE Toolkit](https://github.com/ML-4-SocialGood/CARE#development)

V našem pokusu s Qwen3-VL skóruje dvojici snímků adaptovaný dekodér a obrazový enkodér zůstává zamražený. CARE by při případném pilotu změnilo přímo embedding snímku. Přínos textového signálu by se dal měřit proti stejně dotrénovanému obrazovému CLIPu na stejných datech. Pro mloky má původní galerie jen 51 jedinců s oběma hlavními pohledy. Dosavadní holdout ARI metody D je 0,489104. [Rozbor pohledů](20_mloci_analyza_pohledu.md) · [Náš běh s Qwenem](23_mloci_qwen_vlm_reranker.md)
