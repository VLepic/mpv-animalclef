# Rysí validace se stejnou velikostí a pohledy jako soutěž

**Výsledek na Kaggle** · Veřejné ARI 0.61143 · [Odevzdání 59720250](odevzdani/kaggle_result.json)

Odevzdání **59720250** získalo 11. prosince veřejné skóre **0,61143**. Čtyři rysí fotografie se připojily ke čtyřem skupinám a přidaly deset párových vztahů k potvrzené želví variantě 59720218. Rozdíl ve veřejném skóre vůči tomuto základu činí **0,00000**. `odevzdani/zelvy_podle_vzhledu_a_data_a_rysi_podle_kresby_srsti.csv` · [Potvrzení Kaggle](odevzdani/kaggle_result.json) · `odevzdani/plan.json` · [Výsledek výchozího odevzdání](../75_turtle_unseen_seasons/kaggle_result.json)

Skupiny určovala shoda globálního modelu dvou referencí a modelu s lokální kresbou srsti. Na původních označených snímcích bylo správných všech 14 různých přidaných párů pěti jedinců po započítání každého páru pouze jednou napříč novými a předchozími sadami. Čtyři soutěžní změny mají stejný rozsah jako místní zásahy. Samostatná rysí varianta před doplněním želv souhlasí u všech 1 463 fotografií ostatních druhů s odevzdáním 59704689. `rysi_pripojeni_podle_boku_a_kresby_srsti.csv` · `manifest.json` · `agreement_pairs.csv`

| Sada | Fotky / jedinci | Výchozí ARI | Přidané páry | Chybně přidané | Změna ARI |
|---|---:|---:|---:|---:|---:|
| Celý nový panel | 946 / 48 | 0,33798 | 6 | 0 | +0,00016 |
| Samostatně shlukovaní jedinci mimo trénovací galerii | 546 / 15 | 0,36289 | 6 | 0 | +0,00022 |
| Samostatně shlukovaní jedinci známí z galerie | 400 / 33 | 0,29636 | 3 | 0 | +0,00034 |
| Původní holdout | 384 / 36 | 0,37264 | 5 | 0 | +0,00042 |
| Doplňková sada se samostatným shlukováním LoRA | 512 / 13 | 0,23789 | 0 | 0 | 0 |

Pozdější kontrola na devíti sestavách našla jedno chybné připojení ke skupině 110 fotografií. Soutěžní CSV připojuje fotografie pouze ke skupinám po dvou nebo po čtyřech. U těchto přesných velikostí bylo na všech označených panelech správných 10 z 10 různých přidaných párů. [Rozsah a dopad při změně populace](../157_species_mean_ari/README.md)

Na nových panelech je dohromady devět různých přidaných párů tří rysů. Šest párů se opakuje mezi smíšeným panelem a panelem nových jedinců. U známých jedinců pochází celý přínos z jediného připojení. Globální model samostatně našel na smíšeném panelu osm správných párů. V soutěži by přidal 33 párů a ve dvou případech by k jedné skupině připojil tři původní samostatné fotky najednou. Pro kandidáta jsme zvolili shodu obou modelů, která v každém případě připojuje jednu fotku ke skupině o dvou až čtyřech snímcích. `evaluation.csv` · `merges.csv` · `sensitivity.csv`

Panel 946 má 418 levých, 440 pravých, 36 zadních, 37 čelních a 15 neurčených pohledů. Trénink galerie modelů, výběr prahů a hodnocení oddělujeme podle identity. Všech 946 fotek leží mimo galerii použitou k dotrénování MiewID a LoRA. Některé byly použity v dřívějších hodnoceních. Na archivovaných 946 soutěžních a 384 odložených fotkách byly všechny párové vztahy shodné po HDBSCAN, skupinovém sloučení ve fázi A, ve fázi F a po posledním kroku HardNet. Kontrola posledního kroku na archivu využívá uložená lokální skóre. Na nových fotkách proběhly všechny kroky znovu, včetně SIFT/LightGlue na přímých a zrcadlených pohledech a výřezů HardNet 10×. Přenos zafixovaných modelů 83 jsme rovněž ověřili na všech jejich původních přiřazeních v plné a anonymní galerii. `panel_photos.csv` · `reproduction.csv` · `transfer_checks.csv` · [Protokol](protokol.md)

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.lynx_shadow_parent
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_shadow_eval
```
