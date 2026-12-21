# Rozdělení malých skupin želv mezi roky na dalších panelech

Na šesti plně označených panelech pravidlo 97 správně rozdělilo jedinou skupinu. V panelu `other_animals` oddělilo jednu fotku želvy t053 od dvou fotek želvy t287. Odstranění obou chybných párů přineslo po sezónním kroku 75 zisk želvího ARI 0,00052. Na obou 500snímkových panelech z pokusu 169 pravidlo žádnou skupinu nerozdělilo. Před krokem 75 byla opravena stejná skupina. Podmínka správného rozdělení alespoň dvou skupin zůstala v obou případech nesplněná a rezerva 97 zůstává mimo plán odevzdání. `summary.csv` · `decision.json` · `archive_pairs.csv`

Pravidlo hledá skupiny pořízené přesně ve dvou kalendářních letech. Na jedné straně musí být jediná fotografie, na druhé jedna až tři. K rozdělení dojde, pokud všechny tři postupy přiřadí fotografie z obou let do oddělených skupin. Hlasují druhý průchod HardNetu, model založený na vzhledu a model propojující vzhled s kalendářem. Šest plných panelů tvoří dvě sestavy z pokusu 124, dvě ze 125 a obě označené populace ze 169. Sezónní modely se učily bez hodnoticích identit. [Protokol](protokol.md) · `archive_evaluation.csv` · `extra_evaluation.csv`

| Postup | Správně odstraněné / odstraněné páry na šesti panelech | Dotčené skupiny | Nejnižší změna ARI |
|---|---:|---:|---:|
| Tři postupy před 75 | 2/2 | 1 | 0 |
| Tři postupy po 75 | 2/2 | 1 | 0 |
| Samotný HardNet před 75 | 3/3 | 2 | 0 |
| Samotný HardNet po 75 | 3/8 | 5 | −0,00055 |

HardNet před krokem 75 splnil číselné kritérium díky třem párům ze dvou dřívějších panelů. Na obou nových plných panelech před 75 nezasáhl a po 75 rozpojil pět správných párů. Na soutěžních datech předpověděly HardNet i pravidlo se třemi hlasy všech osm stejných odebraných párů ve čtyřech skupinách. Ve dvou smíšených sestavách se společně objevily konce tří z těchto osmi párů. Pravidlo opět rozdělilo všechny tři. Jejich identita na soutěži zůstává neznámá. `extra_pairs.csv` · `competition_contexts.csv`

Přepočet zopakoval predikci 97 na soutěžních fotkách a dvou archivovaných polovinách. Před vyhodnocením jsme na osmi dalších plných a smíšených panelech obnovili sezónní krok 75. Všech jedenáct kontrol shody mezi páry vyšlo bez rozdílu. `archive_reproduction.csv` · `extra_reproduction.csv` · [Výpočet](../turtle_year_cut_transfer.py)

```bash
python -m experiments.turtle_year_cut_transfer archive
python -m experiments.turtle_year_cut_transfer extra
python -m experiments.turtle_year_cut_transfer summary
```
