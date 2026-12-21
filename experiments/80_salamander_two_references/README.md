# Rozdělení skupiny při shodě se dvěma referenčními fotkami

Pevné pravidlo dvou referencí správně přiřadilo 110 ze 111 přijatých hřbetních snímků při vyhledávání mezi všemi ostatními označenými fotografiemi. Po skrytí všech referencí skutečného jedince přijalo jeden z 784 dotazů, opět stejnou chybnou identitu u stejné fotky. Kontrola s jedinou referencí správně přiřadila 231 z 238 přijatých snímků a ve zcela neznámé galerii udělala osm záměn. Druhá reference snížila počet chybných přiřazení i pokrytí. `retrieval.csv` · `gallery_metrics.csv`

| Zkouška s pevnými prahy | Fotek nebo dotazů | Správně přijaté | Chybně přijaté |
|---|---:|---:|---:|
| Každá fotka proti všem ostatním, první polovina | 389 | 38 | 1 |
| Každá fotka proti všem ostatním, druhá polovina | 395 | 72 | 0 |
| Vyčlenění všech dotazů najednou, 12 epizod první poloviny | 3 756 | 92 | 12 |
| Vyčlenění všech dotazů najednou, 12 epizod druhé poloviny | 3 804 | 183 | 0 |
| Společný holdout s úplnou galerií mimo 384 fotek, pohled shora | 156 | 4 | 0 |

První reference potřebuje alespoň 80 odpovídajících míst, druhá 48 a zároveň náskok 16 před každou jinou identitou. Vyzkoušeli jsme i prahy kalibrované na druhé polovině bez použití hodnocených identit během kalibrace. Na soutěži daly obě varianty stejné návrhy. Výsledky epizod obsahují opakované snímky. [Protokol](protokol.md) · `rules.json` · `calibration.csv` · [Výpočet](../salamander_two_references.py)

V 150 přirozeně vzniklých skupinách označených epizod a holdoutu nepřinesla pevná varianta žádnou změnu. V uměle vytvořených skupinách 52 vizuálně blízkých fotek odebrala varianta odpojující nejmenší potvrzenou identitu 22 135 vztahů, přičemž 20 z nich bylo správných. V 388 skupinách s přidanými cizími snímky správně přerušila 17 ze 17 vztahů ve čtyřech případech. Všech 59 čistých skupin zachovala. Počty zahrnují opakované vztahy napříč skupinami. `group_metrics.csv`

Na soutěži návrh zasahuje tři skupiny o 5, 7 a 52 fotkách. Odpojení nejméně zastoupeného přiřazeného jedince by odebralo 4, 6 a 100 párů. Oddělení všech přiřazených identit a ponechání nepotvrzených fotek v samostatné skupině by odebralo 7, 11 a 284 párů. Soutěžní identity jsou skryté a přirozené odložené skupiny zatím změnu neověřily. Kvótu jsme ponechali dalším pokusům. `test_fixed_groups.csv` · [Kontrola zdroje záměn](../81_salamander_reciprocal_gallery/README.md)
