# Měkká podpora stejné galerijní identity u mloků

Společná podpora z galerie zlepšila párové AP mezi pohledem shora a zprava na 384 společných snímcích z 0,02826 na 0,03300 a na 167 doplňkových snímcích z 0,01789 na 0,30521. Druhá sada má vlastní základ podle skvrn 48/24. Na společném holdoutu žádný nový spoj celé skupiny s referenční podporou neprošel a na soutěžních fotkách pravidlo rovněž nezměnilo žádnou skupinu. Lokální pořadí párů tedy nestačilo ke změně soutěžní predikce.

| Varianta při všech dostupných referencích | Nové správné / chybné páry na společném holdoutu | Změna ARI na společném / doplňkovém holdoutu | Nové soutěžní páry |
|---|---:|---:|---:|
| Sloučení podle přímých obrazových shod | 12 / 11 | +0,01769 / +0,05451 | 9 |
| Sloučení s podporou galerie | 0 / 0 | 0,00000 / +0,03078 | 0 |

Přímá varianta na doplňkové sadě přidala všech devět párů správně. Na společné sadě však nebyla správná ani jedna vazba ze tří při jednom spojení singletonu s trojicí. Další spojení singletonu se čtveřicí přineslo jeden správný a tři chybné vztahy. V původní skupině mohou být různé identity. Rozšíření o nový kvalitní pár pak přenese chybu na ostatní členy. Přesnost přidaných párů 52,2 % nesplnila podmínku pro odevzdání.

Při úplné výměně skupin vychází na soutěžních snímcích asi desetina dřívějšího počtu spoluzařazených párů a na doplňkových fotkách vyšla průměrná změna ARI záporná u obou variant. Čtyři masky známých identit dávají u přímé varianty totožné predikce, protože nepoužívá galerii. Experiment zůstal lokální. `evaluation.csv` · `calibration.csv` · `decisions.json`

V každé epizodě se pár dvou fotek učí rozlišovat kombinací kosinů MiewID a LoRA, absolutních a normalizovaných shod LightGlue na kresbě, pohledu a rozdílu proti pátému sousedovi. Plná varianta přidává shodu nejpravděpodobnějších galerijních identit, podobnost rozložení jejich skóre, nejsilnější společnou podporu a její náskok před alternativním jedincem. Pro vyhodnocení jsou obě kohorty fotografií vyloučeny z reference. Reprodukce po experimentu 65 je `OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python -m experiments.shared_reference`. [Protokol](protokol.md) · [Kód](../shared_reference.py)
