# Přiřazení želvích skupin ke starším fotografiím

MiewID a druhová LoRA správně pojmenovaly všech 93 přijatých ročních částí skupin v řidším panelu. Pro opravu vztahu mezi dvěma skupinami však potřebujeme určit obě strany. Na čtyřech označených panelech žádná ze zkoušených variant nezměnila jediný pár v dosavadní predikci. `evaluation.csv`

Podobnost s pojmenovanými fotkami z předchozích let jsme měřili zvlášť proti jednomu a dvěma referenčním dnům. Model důvěry se učil na 902 dotazech z let 2012–2016, práh jsme vybírali na 383 dotazech z let 2017–2018. Tréninkové a kalibrační identity byly oddělené od sebe i od původních hodnoticích panelů. Dotazy stejného jedince se při vývoji mohou překrývat. Při výběru prahu jsme část známých želv z galerie záměrně skryli. `calibration.csv` · `members.csv`

| Model s MiewID | Počet referenčních dnů | Správná přijetí na plné kalibraci | Přijaté části soutěžních skupin |
|---|---:|---:|---:|
| Zmrazený MegaDescriptor | 1 | 203/205 | 31 |
| Zmrazený MegaDescriptor | 2 | 160/160 | 29 |
| MegaDescriptor s LoRA | 1 | 204/205 | 32 |
| MegaDescriptor s LoRA | 2 | 161/162 | 30 |

Na panelech 2019–2020, 2021–2022 a na společném holdoutu bylo s LoRA a jedním referenčním dnem správných 35/35, 28/28 a 15/15 přijetí. Na soutěži pouze LoRA se dvěma dny navrhla spojit jednočlennou a pětičlennou skupinu z různých let. Shoda obou verzí MegaDescriptoru toto spojení nepotvrdila. Pro těchto pět nových párů chybí příklad přenosu na označených skupinách, proto pokus zůstává místní. `observations.csv.gz` · [Předem stanovený postup](protokol.md) · [Výpočet](../turtle_historical_identity.py)
