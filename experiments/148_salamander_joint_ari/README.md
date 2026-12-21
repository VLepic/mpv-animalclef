# Přínos mločí většiny ke společnému ARI čtyř druhů

V průměru čtyř druhových ARI přinesla mločí většina na prvním 689snímkovém panelu **+0,00481** na obou základech. Na druhém přinesla **+0,00960** proti 63 a **+0,01118** proti 107. Toto měření nyní rozhoduje o zařazení do fronty. Další měření uvedená níže používají sloučené páry všech druhů. [Přepočet](../157_species_mean_ari/README.md) · `macro_sensitivity.csv`

Ve všech **128 sestavách po 2 409 fotografiích** získala mločí většina společné ARI. Zisk se pohyboval od **+0,00033 do +0,00117**. Každý výsledek počítá jedno ARI přes všechny druhy. Každou kombinaci jsme ověřili přímým výpočtem nad jednotlivými štítky. Sestavy se překrývají a zahrnují dvě odložené mločí populace. `full_panels.csv` · `decision.json`

| Mločí panel | Předchozí metoda | Rozsah změny společného ARI |
|---|---|---:|
| První, 689 | 63 nebo 107 | +0,00033 až +0,00065 |
| Druhý, 689 | Kresba hřbetu 63 | +0,00049 až +0,00105 |
| Druhý, 689 | Opakovaná hustota 107 | +0,00056 až +0,00117 |

V náhodných výběrech jedné čtvrtiny fotografií každého druhu bylo zlepšení v **89,5 %** konfigurací. Při výběru jedné poloviny v **99,7 %** a při třech čtvrtinách ve **100 %**. Pro každou velikost používáme 128 náhodných výběrů na každou sestavu, sdílených uvnitř párového porovnání. Soutěžní rozdělení zveřejněných bodů na jednotlivé druhy a identity není známé. Ještěří panel zastupují opakované odchyty u příbuzného druhu. `sensitivity.csv` · `public_scenarios.csv.gz`

Pro základ 107 přijmeme na skutečné soutěžní sadě 34 změn. Přidají se tím 11 párů a rozpojí se 90. Pro základ 63 můžeme beze změny členství dotčených skupin převzít 33 komponent. Přibyde stejných 11 párů a odstraní se 75. Tento postup dovoluje zohlednit výsledek předchozího odevzdání a do nejlepší doložené varianty přenést jen ověřené změny. `parent_compatibility.csv` · `test_pattern63.csv` · `test_density107.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.salamander_joint_ari
```
