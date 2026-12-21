# Přesunutí jediné rysí fotografie mezi skupinami

**Žádná soutěžní fotografie neměla dostatečný důkaz pro opuštění současné skupiny a současně pro přijetí jinou skupinou.** Výsledek platí pro rysí část skutečného odevzdání 59720272 i po přidání 59 vztahů z pokusu 189. Na původním základu mělo 56 soutěžních fotek významný rozpor s dvojicí členů vlastní skupiny a všech 56 zároveň silnou přímou lokální shodu s některým jejím členem. Po 189 mělo takový rozpor 59 fotek. U 58 prokázala lokální geometrie oporu původní skupiny, u zbývající fotografie ji poskytla shoda změřených regionů těla s jiným členem skupiny. `decision.json` · `queries.csv.gz`

| Soutěžních 946 fotografií | Původní skupiny z 59720272 | Po změně 189 |
|---|---:|---:|
| Způsobilá fotografie s maskou a levým nebo pravým bokem ve skupině velikosti 3–25 | 112 | 138 |
| Dva členové zdroje, u nichž lze změřit stejný bok dotazu | 105 | 124 |
| Alespoň jedna dvojice těchto členů má také silnou vzájemnou shodu | 91 | 107 |
| Změřený rozpor dotazu s oběma členy takové dvojice | 56 | 59 |
| Zůstává rozpor bez odporující silné pozitivní opory uvnitř zdroje | 0 | 0 |
| Přijetí do jiného cíle dvěma svědky, posuzované samostatně | 2 | 2 |
| Přijetí při požadavku, aby oba cíloví svědci řadili dotaz mezi 16 vnějších sousedů | 0 | 1 |
| Přijatý celý přesun | 0 | 0 |

Dotaz 1135 byl po 189 jediným soutěžním snímkem se vzájemně podpořeným cílem. V jeho zdroji jsme nenalezli dvojici stejnobokých svědků se silnou shodou mezi sebou. Samotné cílové skóre proto přesun neopravňovalo.

## Odložené hodnocení

Na čtyřech kalibračních obměnách 13 rysů i na 11 odložených sestavách neprošel žádný celý přesun. Přijatých přidaných párů bylo **0**, odebraných rovněž **0**. Přesnost obou typů změn proto nelze odhadnout. Změna ARI byla **0** na obou úplných panelech po 946 fotkách, na 546 snímcích mimo galerii, populacích A/B i na všech šesti směsích se skutečnými soutěžními fotkami. Po vynechání kteréhokoli hodnotitelného zvířete zůstává změna nulová. Výsledek platí i při použití nejvolnějšího předem stanoveného 20. percentilu a 16 sousedů bez požadavku na přímou lokální shodu cíle. `calibration.csv` · `evaluation.csv` · `leave_one_out.csv`

Na původním základu zůstaly po vyloučení pozitivní opory uvnitř zdroje tři potenciální dotazy na smíšeném úplném panelu, šest na zastropovaném a jeden v nové směsi A. Po 189 byly počty na těchto třech sadách stejné. Ani jeden z dotazů nezískal potřebné dva cílové svědky. Srovnání s pravdou navíc ukázalo omezení samotného regionálního rozporu. Na původním základu byl dotaz skutečně odlišný od obou svědků jen ve **32 ze 128** odložených hodnotitelných případů s rozporem. Po 189 vyšlo **32 ze 137**. Čísla počítají výskyty v sestavách, které sdílejí snímky. V každém z těchto 128 a 137 případů opravdu patřili dva porovnávaní svědci zdroje témuž rysovi.

Při znalosti správných identit jsme samostatně prošli celé skupiny se všemi označenými snímky. V odložených sestavách existovaly na původním základu tři různé fotografie s možností čistého přesunu a alespoň dvěma dostupnými stejnobokými protějšky na obou stranách. Zdroje měly nejméně 31 fotek. Po 189 existovalo takových fotografií pět. Do původního velikostního rozsahu se vešla jen fotka **1676**, která se ve druhé směsi populace B mohla přesunout ze tříčlenné skupiny ke dvěma snímkům. Její regionální srovnání neposkytlo dostatečný důkaz k odchodu a chyběla podpora cíle. V této analýze známe pravdu jen u označených členů, na samotné soutěži takový výčet udělat nelze. `known_clean_opportunities.csv`

Po zjištění velikosti těchto zdrojů jsme jednou diagnosticky vypustili horní hranici 25. Na testu se počet způsobilých dotazů zvýšil na 618 a 644. Regionální rozpor se našel u 450 a 453, po vyloučení silné pozitivní zdrojové opory zůstaly **dva na každém základu**. Ani jeden neměl doložený dvousnímkový cíl. V odložených sestavách rozšíření rovněž nevedlo k žádnému přesunu. [Dodatečné zadání](dodatecna_kontrola.md) · `wide_source_evaluation.csv` · `wide_source_queries.csv.gz`

## Obrazové důkazy a reprodukce

Na 479 trénovacích fotkách 15 jedinců jsme měřili shodu stejného boku v šesti odpovídajících polích maskovaného výřezu. Každý platný pár má alespoň tři společně pokrytá pole. Regrese používá regionální vektory a jejich rezidua z prostorově adaptovaného MegaDescriptoru 134. Po omezení příkladů pro každou kombinaci identit získala 935 kladných a 4 857 záporných dvojic. Silná regionální shoda začínala skórem 0,672. Hranice pro výrazný rozpor činily 0,052, 0,120 a 0,282. Odchod vyžadoval změřený rozpor se dvěma stejnobokými snímky, které samy vykazovaly silnou shodu. Pro přijetí musely dvě cílové fotky potvrdit regionální kresbu a nezávislý tělový embedding MiewID 135 s vyšší podobností než nejlepší člen zdroje. Navíc ověřujeme pořadí dotazu ze strany obou cílových svědků. [Zmrazená definice](protokol.md) · `appearance.json` · [Skript](../lynx_two_sided_relocation.py)

Pokus 85 samostatně odpojoval odlehlé snímky, 86–89 prověřovaly nebo dělily existující skupiny. Pokus 119 používal konflikty vůči pojmenované galerii, 120 obměňoval fotografie a 121 odhadoval správnost skupinových řezů. Tady se jedním rozhodnutím hodnotí všechny zrušené vztahy zdroje i všechny nové vztahy cíle. Původní soutěžní skupiny jsme ověřili proti potvrzenému CSV 59720272 a druhý základ proti souboru a kontrolnímu součtu 189. Trénovací, kalibrační a odložené identity jsou vzájemně oddělené. Odložené sestavy sdílejí některé identity i snímky, obě nové směsi 189 mají navzájem různé známé rysy. [Původní odpojování snímků](../85_lynx_cluster_outliers/README.md) · [Galerijní konflikty](../119_lynx_conflicting_gallery/README.md) · `../189_lynx_merge_ari_transfer/manifest.json`

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.lynx_two_sided_relocation
```
