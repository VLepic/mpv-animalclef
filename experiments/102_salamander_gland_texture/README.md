# Porovnání celé textury mločí žlázy

Přidání fotografické textury do vyhledávání rozšířilo seznam kandidátů na hlavním holdoutu z 68 na **109 skutečných mezihledových párů z 208 možných**. Pro výběr jsme v každém směru použili deset nejbližších fotografií podle textury, teček a globálního obrazu. Počet prověřovaných kandidátů vzrostl z 5 763 na 8 041. Kombinovaná regrese přijala 11 přímých shod, všechny byly správné. Po kontrole členů obou skupin přibylo devět správných vztahů dvou zvířat a mločí ARI vzrostlo z 0,47645 na 0,49554. `retrieval.csv` · `model_metrics.csv`

| Hodnoticí sada a základ | Správné / všechny přímé shody | Správné / všechny nové vztahy po spojení skupin | Změna ARI |
|---|---:|---:|---:|
| Původní holdout, 384 fotek | 11/11 | 9/9 | +0,01908 |
| Všech 718 odložených fotek, HDBSCAN | 18/20 | 24/25 | +0,01742 |
| Stejných 718 fotek, galerijní základ | 18/20 | 52/54 | +0,03892 |
| První samostatná polovina, 694 fotek | 5/6 | 4/8 | +0,00272 |
| Druhá samostatná polovina, 694 fotek | 18/20 | 22/22 | +0,01926 |

Na každé 694snímkové polovině jsme spojení posuzovali s modelem i prahem naučeným na jiných jedincích z opačné poloviny. Na první polovině jediná chybná přímá shoda zhoršila přesnost změn celých skupin pod předem stanovených 90 %. Přitom souhrnné ARI přesto stouplo. Na soutěži by model z původního rozdělení přidal 27 párů. Celých 25 pochází ze spojení dvou pětičlenných skupin. Modely vyvinuté na obou oddělených polovinách se po kontrole členů neshodly na žádném soutěžním sloučení. Rozšíření zůstává místní. `evaluation.csv` · `added_pairs.csv.gz` · [Protokol](protokol.md)

Při extrakci jsme ověřili shodu středů teček s původním výřezem u všech 2 071 dostupných fotografií. Spojitá mapa zachycuje tmavé detaily a jejich kontrast vůči okolí. Po výběru jedné z 324 transformací podle celého výřezu se afinní zarovnání dále zpřesňuje na části obrazových polí a měří na zbývajících polích, pak se role vymění. Počáteční výběr transformace používá celou žlázu. Nejde proto o dva nezávislé fotografické důkazy. Napříč výběry jsme detailně zpracovali 85 082 kombinací páru a polohy. V doplňkové kontrole na 80 výřezech měl jemný obraz při známém geometrickém převodu medián korelace 0,985 a po nahrazení náhodnou texturou při zachování masky 0,012. `synthetic.csv` · [Obrazové měření](../salamander_gland_texture.py) · [Učení a vyhodnocení](../salamander_gland_texture_eval.py)
