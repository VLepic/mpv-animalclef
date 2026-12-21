# Určení želvy podle bodů kresby na těle

Ve dvou měřítkách jsme porovnali 44 305 různých dvojic dotazované a historické fotografie. Ze tří obrazových modelů jsme pro každý snímek brali až šest nejpodobnějších setkání z každého modelu. Pro srovnání v masce těla jsme použili slabší ze dvou geometrických shod HardNetu. Zpracování zahrnulo 8 047 různých fotografií. `shortlist.csv.gz` · `local_scores.csv.gz`

| Označený výběr | Správné hlasy při jednom referenčním dni | Správné hlasy při dvou dnech |
|---|---:|---:|
| Kalibrace s celou galerií | 48/48 | 62/62 |
| 2019–2020 | 26/26 | 21/21 |
| 2021–2022 | 46/46 | 57/57 |
| Řidší panel | 30/30 | 34/34 |
| Společný holdout | 18/18 | 21/21 |

Pro jeden referenční den vyšla minimální podpora 7 a náskok 6 před jiným jménem. U dvou dnů vyšly obě hodnoty 4. V každé variantě zahrnula kalibrace osm správně určených želv. Na novější sezónní sadě vedlo i jediné přiřazení ve skupině ke správnému doplnění 110 vztahů pro jednu želvu. Dvoudenní varianta doplnila 364 vztahů pro jinou želvu, z toho 188 mezi roky. Každý z výsledků pochází z jediného sloučení. Při požadavku na pokrytí alespoň poloviny fotek skupiny se skupiny nezměnily. `calibration.csv` · `evaluation.csv`

Na soutěži získalo jméno 28 snímků při jednom referenčním dni, celkem 17 různých jmen. U dvou dnů to bylo 47 snímků a 25 různých jmen. Žádné dělení ani sloučení nesplnilo podmínky, takže výsledek nevyžaduje odevzdání. `votes.csv.gz` · [Protokol](protokol.md) · [Výpočet](../turtle_gallery_patches.py)
