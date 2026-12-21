# 26 – Soutěžní odevzdání s dotrénovaným LightGlue pro rysy

Dne 18. 11. 2026 obdrželo odevzdání **58514080** veřejné ARI **0,35738**. Proti dosavadnímu maximu **0,36236** (odevzdání 58482708) je výsledek o **0,00498 nižší**. Kaggle API vrátilo stav `COMPLETE`. SHA256 souboru znovu staženého podle ID odpovídá místnímu CSV. [Odevzdání na Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · `../../outputs/lynx_lightglue_finetune/competition_inference/submission.csv`

| Srovnání | Původní WildFusion | WildFusion s dotrénovaným LightGlue |
|---|---:|---:|
| Lokální holdout ARI rysů | 0,256092 | 0,279185 |
| Veřejné ARI společného CSV | **0,36236** | 0,35738 |
| Počet shluků pro 946 soutěžních fotek rysů | 104 | 91 |
| Rysí dotazy přijaté ke známé identitě | 436 | 306 |

Použili jsme přesně checkpoint druhé epochy z metody 18, vybraný na tuningu původní galerie. WildFusion kombinuje finální MegaDescriptor trénovaný na všech 2 957 označených fotografiích rysů s ALIKED a dotrénovaným LightGlue. Na 158 158 původních kandidátních dvojicích proběhlo nové porovnání v FP32. Obě kalibrace se reprodukovaly na původním tuningu. Použité parametry byly k = 5, přijetí známého jedince od 0,5 a average-link clustering od 0,075. [Lokální experiment](18_rysi_lightglue_finetune.md) · `../../outputs/lynx_lightglue_finetune/competition_inference/submission_manifest.json`

Kontrolní inference s dřívějšími skóre obnovila všech 946 původních rysích štítků. Nové CSV má všech 2 409 jedinečných ID v pořadí vzoru. Změnilo se 670 rysích štítků. Po porovnání členství ve shlucích přibylo 6 127 společně přiřazených dvojic rysích fotografií a 4 777 dřívějších spojů zaniklo. U 689 mloků, 500 želv a 274 ještěrů se každý řádek přesně shoduje s předchozím nejlepším CSV. Veřejný výsledek tedy hodnotí jedinou změněnou druhovou větev. Z agregovaného ARI nelze určit samostatné ARI rysů ani chybovost jednotlivých spojů. `../../outputs/lynx_lightglue_finetune/competition_inference/export_verification.json` · [Ověřené výsledky](../KAGGLE_RESULTS.md)

Pro další izolované změny druhů má jako výchozí CSV přednost původní WildFusion s ověřeným ARI 0,36236. `../../outputs/lynx_wildfusion/submission.csv`

Export lze zopakovat z `/workspace` příkazem `PYTHONPATH=/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch python tools/generate_finetuned_lightglue_submission.py`. SHA256 odeslaného CSV je `8e7ccc6641d8cae1604da793739bf9875213443d9b6508f1000c8d0c3885b666`. [Exportní skript](../../tools/generate_finetuned_lightglue_submission.py)
