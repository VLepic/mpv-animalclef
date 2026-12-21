# Druhový průměr ARI a pět naplánovaných odevzdání

Organizátoři původního AnimalCLEF 2026 počítali **ARI zvlášť pro každý ze čtyř datasetů a výsledky zprůměrovali**. Pro výběr odevzdání proto používáme jako hlavní místní měření druhový průměr. Změna jediného druhu přidává přesně čtvrtinu jeho změny ARI. Školní Kaggle potvrzuje ARI, ale neupřesňuje agregaci ani složení veřejné části. Čísla níže jsou z označených lokálních panelů. [Zpráva organizátorů, oddíl 2.2](https://ceur-ws.org/Vol-4283/paper316.pdf#page=4) · [Školní soutěž](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/overview) · [Protokol](protokol.md)

| Změna | Dopad na průměr čtyř druhů | Rozhodnutí |
|---|---:|---|
| 75, želvy podle vzhledu a data | +0,00120 až +0,00915 na devíti sestavách | První plánovaný pokus |
| 84, připojení rysa podle srsti | +0,000039 a −0,000030 na dvou panelech s 946 fotkami | Ve frontě jsou pouze čtyři malé cílové skupiny. Přesná velikostní obdoba měla 10/10 správných různých párů |
| 107, opakované dělení mloků | 0 až +0,00397 na šestnácti sestavách, z toho dvě beze změny | Zachovat samostatný srovnávací pokus |
| 135, maskované rysí tělo s LoRA | +0,00236 a +0,00337 nad 84. Nad základem před 84 vyšlo +0,00240 a +0,00334 | Oba panely s 946 snímky podporují pokus na obou možných základech |
| 146, většinový souhlas mločích adaptérů | +0,00481 a +0,01118 nad 107. Nad 63 vyšlo +0,00481 a +0,00960 | Oba panely s 689 snímky podporují pokus. Na šesti smíšených panelech nad 107 také +0,00390 až +0,01511 |

Přepočet zahrnuje 64 kombinací metody, panelu a předchozího řešení. Každý plný výsledek jsme ověřili přímým výpočtem ve scikit-learn. Při výběru náhodné poloviny fotek měla varianta 135 vůči 84 na úplných panelech kladnou změnu v 71,9 % a 81,8 % výběrů. U 146 vůči 107 vyšlo 98,6 % a 100 %. Pro každý panel jsou uložené i výsledky při náhodném výběru celých identit. V obou způsobech vzorkování používáme 256 dělení a obě doplňkové poloviny. Fotografie a identity se mezi některými výchozími panely překrývají. `panels.csv` · `sensitivity.csv` · `splits.csv.gz`

**Omezení rysího pokusu 84.** Na pozdějším panelu přibyla chybná vazba na skupinu o 110 fotkách. Správné v tomto sloučení byly jen 4 ze 110 nových párů. Napříč devíti panely tak bylo správných 35 ze 141 různých přidaných párů. Soutěžní CSV připojuje jednotlivé fotografie ke skupinám o velikosti dvě nebo čtyři. U těchto přesných velikostí bylo na označených datech správných všech deset různých přidaných párů. Toto porovnání podle velikosti vzniklo dodatečně a má malý vzorek. `lynx84_pairs.csv`

**Historická kontrola měřítka.** U dvou dříve vyhodnocených CSV jsme ověřili kontrolní součty stažených souborů a porovnali všechny páry napříč druhy. Změnilo se přiřazení jediného ještěřího páru, veřejné skóre přitom kleslo z 0,76675 na 0,76448. Při náhodném výběru poloviny ze všech fotek mohl jeden změněný pár v každé z 512 simulací změnit společné ARI nejvýše o 0,00029. Při čtvrtinovém výběru byla největší mez 0,00128. Jedno společné ARI na takových výběrech velikost historické změny nevysvětluje. Skutečné složení veřejné části školní soutěže zůstává neznámé. `history.json` · `historic_scale.csv`

Pro horní mez jsme použili počet současných společně přiřazených párů (P) v podmnožině a původní veřejné skóre (s) snížené o polovinu jednotky zaokrouhlení. Po přidání jedné vazby je jmenovatel společného ARI alespoň ((P+1)/2), pokud předpovězená hustota nepřekračuje polovinu všech párů. Změna čitatele po započtení původního skóre má absolutní hodnotu nejvýše (1-s/2), pro pravý i nepravý pár. Horní mez absolutní změny skóre je tedy ((2-s)/(P+1)). Podmínka hustoty platila u všech zkoušených výběrů. [Výpočet](../species_mean_ari.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.species_mean_ari
```
