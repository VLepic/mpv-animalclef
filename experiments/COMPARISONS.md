# Srovnávací pokusy 01–09

[Rejstřík experimentů](README.md) · [Výsledky na Kaggle](../docs/KAGGLE_RESULTS.md)

Šest dalších pokusů proběhlo po soutěžním odevzdání 58521685 s veřejným ARI **0,41899**. Pět používá původní lokální split s volbou parametrů na tuningu a vyhodnocením na holdoutu. Šestý používá geometrický rozbor neoznačených ještěřích fotografií. Pozdější odevzdání 58527761 spojilo pokusy **03 a 06** a dosáhlo veřejného ARI **0,43898**. [Záznam kombinovaného odevzdání](../docs/methods/30_submission_graf_rysi_registrace_jesteri.md) · [Srovnání CSV](results/comparison.csv) · `results/metrics.json`

| Pokus | Druh | Kontrolní ARI | Holdout ARI | Rozdíl |
|---|---|---:|---:|---:|
| 01 · Kalibrace podle pohledu | Mloci | 0,489104 | 0,479444 | −0,009659 |
| 02 · Korekce hustoty sousedů | Mloci | 0,489104 | 0,476222 | −0,012882 |
| 03 · Graf vzájemných sousedů | Rysi | 0,256092 | **0,338747** | **+0,082655** |
| 04 · Přiřazení známých jedinců po shlucích | Rysi | 0,256092 | **0,320266** | **+0,064174** |
| 05 · Rozdíl nejlepších dvou známých identit | Mořské želvy | 0,825775 | 0,822423 | −0,003352 |
| 06 · Složení dvou geometrických transformací | Ještěři | — | — | Jedna ověřená nepřímá hrana, 12 → 14 dvojic uvnitř shluků |
| 07 · Graf HSU Lab s kontrolou skvrn | Ještěři | — | — | 14 → 29 dvojic. Veřejné ARI 0,43898 → **0,47044** |
| 08 · Reprodukční běh HSU Lab A–F a úpravy | Všechny druhy | 0,399408 | **0,448657** | Veřejné ARI 0,47044 → **0,60411** |
| 09 · Sladění nastavení s HSU Lab a delší trénink | Rysi, mloci, želvy | 0,448657 | **0,510378** | Veřejné ARI 0,60411 → **0,54651** |

## 01 · Kalibrace podle pohledu u mloků

Počet shod z D jsme kalibrovali zvlášť pro dvojice shora–shora, zprava–zprava a shora–zprava. Izotonická kalibrace i prahy používají pouze ladicí dvojice. Ladicí sada vybrala plně oddělené kalibrační křivky a prahy 0,50 pro přijetí známého jedince a 0,15 pro shlukování. Klesl počet chybných spojů z 18 na 11, ale ubylo šest správných spojů a celkové ARI se snížilo. Při stejné sadě prahů měla kontrola s jednou společnou křivkou ARI 0,482836. `results/01_view_calibration/selection.json` · `results/01_view_calibration/metrics.json`

## 02 · Korekce hustoty sousedů u mloků

Od počtu shod jsme odečetli odhad běžné podobnosti kolem obou fotografií. Odhad počítá průměr nejsilnějších sousedů ve stejném typu porovnání. Ladění vybralo osm sousedů, plnou korekci a prahy 24 / 6 pro známé jedince a shlukování. Počet chybných spojů zůstal 18 a správných ubylo pět. Korekce proto v tomto nastavení zhoršila ARI. [Inspirace v lokálním škálování](https://arxiv.org/abs/1710.04087) · `results/02_neighbor_density/selection.json` · `results/02_neighbor_density/metrics.json`

## 03 · Graf vzájemných sousedů u rysů

Z párových skóre WildFusion jsme odvodili graf vzájemných nejbližších sousedů mezi dotazy a počítali Jaccardovu podobnost jejich společných sousedů. Ladění vybralo 20 sousedů, váhu Jaccardu 0,60, práh známého jedince 0,45 a práh shlukování 0,03. Přiřazení ke známému jedinci používá vážené kNN z původní pipeline. [Reciproční sousedé v reidentifikaci](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html)

Kontrola, u které jsme pouze přeladili prahy WildFusion, dosáhla 0,286877. Graf přidal dalších **0,051870 ARI** proti této kontrole. Použití grafových prahů na samotný WildFusion dalo 0,127671. ARI nových jedinců vzrostlo z 0,179457 na 0,273790. Proti původní metodě přibylo 4 067 správně a 1 118 chybně spojených dvojic. Po postupném vynechání každé z 57 pravých identit z hotových predikcí zůstává rozdíl vůči původní metodě kladný ve všech případech. Jde o citlivost na jednotlivé identity ve stávajícím splitu. `results/03_reciprocal_neighbors/selection.json` · `results/03_reciprocal_neighbors/metrics.json`

## 04 · Přiřazení známých rysů po shlucích

Nejdřív jsme shlukli všechny dotazy podle párových skóre WildFusion. Pro každou galerijní identitu se vzalo nejlepší skóre každé fotky a spočítal průměr za shluk. Na tuningu vyšel práh shlukování 0,20, práh přiřazení 0,30 a odstup nejlepších dvou identit 0,12. Holdout má 13 325 správně a 10 302 chybně spojených dvojic oproti 11 031 a 12 331 u dosavadní metody. Kontrola čistého shlukování s vlastním laděním dosáhla 0,228327. Při odebrání jedné identity z hotových predikcí je výsledek ve prospěch nové varianty v 56 z 57 případů. `results/04_group_gallery_consensus/selection.json` · `results/04_group_gallery_consensus/metrics.json`

## 05 · Odstup mezi známými identitami u želv

Pro každou známou identitu jsme vzali nejvyšší kosinovou podobnost fotky vůči galerii. K přiřazení musí vyhrát s dostatečným absolutním skóre a s odstupem od druhé identity. Vybrané prahy byly 0,85 pro nejlepší skóre, 0,025 pro odstup a 0,35 pro shlukování. Oproti původnímu čistému shlukování ubylo 627 chybných a 615 správných dvojic. Celkové ARI kleslo o 0,003352. `results/05_turtle_identity_margin/selection.json` · `results/05_turtle_identity_margin/metrics.json`

## 06 · Nepřímé zarovnání ještěrů přes třetí snímek

Pokud mají dvě fotografie přímou shodu skvrn alespoň 0,60 se stejným třetím snímkem, složíme jejich transformace. Výsledným zarovnáním přímo porovnáme tmavé skvrny krajních fotografií v obou směrech. Hrana vyžaduje podobnost alespoň 0,55 v obou směrech. U páru **15241 / 15451** přes **15437** vyšly hodnoty 0,66075 a 0,66027. Complete linkage tak umožnilo shluk tří snímků a počet dvojic uvnitř shluků vzrostl z 12 na 14. Identitu ještěrů posuzujeme podle obrazové shody, lokální ARI na těchto snímcích nemáme. `results/06_lizard_transitive_registration/composed_pairs.csv` · `results/06_lizard_transitive_registration/metrics.json`

## 07 · Graf HSU Lab pro ještěry s kontrolou skvrn

Na maskovaných výřezech celého zvířete jsme znovu spočítali ALIKED a SIFT s LightGlue pro všech 37 401 dvojic. Graf podle Chen, Shen a Hsu (2026) vytvořil 100 dvojic uvnitř shluků. Varianta s registrovanou kresbou břišních skvrn zachovala 14 původních dvojic a přidala 15. Odevzdání **58529085** s citací článku v poznámce dosáhlo **0,47044**. [Postup a reprodukce](../docs/methods/33_jesteri_hsu_sift_a_skvrny.md) · `results/07_lizard_hsu_graph/comparison.csv` · [Ověřené skóre](results/07_lizard_hsu_graph/kaggle_result.json)

## 08 · Reprodukce HSU Lab A–F

Přepočtené shluky všech čtyř druhů pro všech 2 409 soutěžních ID. Na lokálním výběru 1 152 označených snímků přidali vzájemní sousedé u rysů a mloků společně s vynecháním spojování podle reprezentantů u želv 0,049249 ARI proti referenci. Dosavadní pipeline zde má 0,523052. [Postup a výsledky](../docs/methods/34_hsu_lab_reprodukce_a_f.md) · `results/08_hsu_full/reference_k80_p512/submission_hsu_reference.csv` · `results/08_hsu_full/combined_k80_p512/submission_hsu_combined.csv`

Odevzdání **58532464** s upravenou variantou dosáhlo veřejného ARI **0,60411**. [Ověřené skóre](results/08_hsu_full/combined_k80_p512/kaggle_result.json)

## 09 · Sladění nastavení s vydaným kódem HSU Lab

Na stejných 1 152 snímcích dalo sladěné párování s původními vahami ARI **0,51001**. Po delším tréninku MiewID pro rysy a mloky vyšlo **0,51038**. Největší zisk proti odevzdané variantě mají rysi díky změnám párování. U mloků se výsledek zlepšil po použití nových vah. [Nastavení a výsledky](../docs/methods/35_hsu_sladeni_nastaveni.md) · `results/09_hsu_aligned/short_k300_p1024/metrics.json` · `results/09_hsu_aligned/long_k300_p1024/metrics.json`

Odevzdání **58555711** s delším tréninkem má veřejné ARI **0,54651**, pokles o 0,05760 proti 58532464. [Ověřené skóre](results/09_hsu_aligned/long_k300_p1024/kaggle_result.json)

## Reprodukce pokusů 01–06

Skript se spouští z `/workspace` a k výpočtu stačí archivované vstupy a CPU. Obnoví lokální predikce, záznamy ladění a metriky do `experiments/results`. Kontrolní otisky soutěžních CSV a rozdělení se ověří před a po běhu. [Spouštěcí skript](run_experiments.py) · [Implementace rozhodovacích pravidel](decision_rules.py)

```bash
PYTHONPATH=/workspace/models/lightglue_dependencies python experiments/run_experiments.py
```
