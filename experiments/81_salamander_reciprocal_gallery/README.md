# Ověření místní shody z pohledu referenčních fotek

Požadavek, aby každá ze dvou referencí měla s dotazem více shod než s kteroukoli cizí identitou v galerii, ponechal na soutěži všech 45 původně přijatých přiřazení. Při vynechání po jedné označené fotce ponechal všech 110 správných přiřazení a také jedinou záměnu. Na 12 epizodách druhé poloviny odebral jedno správné přijetí. Záměna v první polovině nadále postihovala tentýž snímek. `retrieval.csv` · `batch_votes.csv`

Při požadavku, aby obě podporující reference pocházely ze dvou různých známých dnů, bylo správně všech 56 přijatých označených dotazů. Po skrytí skutečné identity pravidlo odmítlo všech 784 dotazů. Na soutěžních fotkách přijalo 13 snímků. Žádná původní skupina pak neobsahovala dvě různé potvrzené identity.

V 150 původních přirozených skupinách v hromadných epizodách a na holdoutu nebyla ani jedna skupina se dvěma skutečnými identitami, pro něž by galerie obsahovala po alespoň dvou hřbetních referencích. Když jsme vyloučili vždy pouze danou skupinu a nabídli všechny ostatní označené fotky, existovala jediná taková příležitost ve 21 skupinách. Rozpoznávač obě identity v této skupině nepotvrdil. Tento výsledek odhalil nedostatečnou dostupnost referencí v dosavadní validaci. `groups.csv`

V uměle sestavených skupinách 52 sousedů byly různé identity už před opravou na 1 054 336 z 1 060 800 párových vztahů. Ve dvou označených polovinách měla skupina medián 47 identit z 52 fotek. Po odebrání opakovaných dvojic uvnitř každé sady odstranilo omezené dělení na první polovině 4 673 chybných z 4 674 párů, na druhé 6 655 ze 6 667 a na holdoutu 211 z 211. Vysoký základní podíl různých zvířat výrazně usnadňuje tento test. `unique_pairs.csv`

U největší soutěžní skupiny jsme vyřazovali vždy jednu z pěti galerijních fotek, které mohly splnit podmínky druhé reference. Dvě jednotlivá vyřazení zrušila celý navrhovaný zásah, zbývající tři zachovala návrh odebrat 100 vztahů. Odevzdání jsme nevytvořili. Nové ověření mění při sestavování panelů dostupnost skutečných referencí. `test_reference_sensitivity.csv` · [Protokol](protokol.md) · [Výpočet](../salamander_reciprocal_gallery.py)
