# Mločí žláza na dvou fotografiích ze stejného dne

Prověřili jsme všech 904 soutěžních párů vyfotografovaných ve stejný den shora a zprava. Kombinace žlázy a globálního vzhledu přijala pět přímých shod. Po kontrole členů původních skupin zůstaly dva nové páry. Jeden už obsahuje místní rezerva 99. Přísnější varianta vyžadující současnou shodu samostatného modelu teček nepřidala na soutěži žádný pár. `votes.csv.gz` · `direct_links.csv`

Modely jsme učili a kalibrovali bez fotografií z hodnocených dnů a bez hodnocených identit. V každé třetině podle dne jsme znovu spočítali výběr trénovacích dvojic mezi dostupnými fotografiemi. Po přidání všech stejně datovaných párů v tréninku zůstalo kombinovanému modelu postupně 35, 24 a 21 pozitivních dvojic. Na prvních dvou kalibračních výběrech přijalo pravidlo kombinovaného modelu 4/4 a 3/3 správné shody. Na třetím se potřebný práh nepodařilo stanovit. Samostatný model teček měl vhodný práh jen v první třetině, globální vzhled v žádné. `calibration.csv` · [Protokol](protokol.md)

| Sada a výchozí skupiny | Správné / přijaté přímé shody kombinovaného modelu | Správné / všechny nově spojené páry po ověření skupin | Změna ARI |
|---|---:|---:|---:|
| Původní holdout, 384 fotek | 4/5 | 4/4 | +0,00854 |
| Obě samostatné doplňkové sady po 167 fotkách | 0/0 | 0/0 | 0 |
| Doplňkových 334 fotek, oba způsoby shlukování | 0/0 | 0/0 | 0 |
| Všech 718 fotek, HDBSCAN | 4/6 | 3/5 | +0,00181 |
| Stejných 718 fotek, galerijní základ | 4/6 | 2/2 | +0,00155 |

Po odstranění opakovaných dvojic napříč označenými sadami bylo správných pět ze sedmi změn kombinovaného modelu. Po vyloučení vztahů, které na některém panelu přidala už rezerva 99, zbývají tři správné a dvě chybné dvojice. Jediný další soutěžní pár s podporou slabší varianty proto k rezervě nepřidáváme. `evaluation.csv` · `added_pairs.csv.gz` · [Výpočet](../salamander_same_day_glands.py)
