# Shoda dvou postupů při spojování želv z téhož dne

Po sezónním sloučení 75 přidala shoda obou postupů na pěti starších panelech 51 správných párů z 51 u devíti želv. Na dvou dalších plně označených sadách po 500 fotkách nepřidala žádný pár. Před krokem 75 přidala na těchto dvou sadách jeden správný pár jediné želvy. Předem stanovené minimum tří různých správně spojených zvířat tedy nesplnila ani jedna varianta. Pro samotnou shodu jsme odevzdání nevyhradili. `decision.json` · `summary.csv` · [Protokol](protokol.md)

Tělový postup 125 posuzuje obrazové sousedy. U dvou vícečlenných skupin vyžaduje dvě shody bez společné fotografie. Postup 168 porovnává hlavu i tělo, zohledňuje odhad strany pohledu a vyžaduje podporu pro každého člena obou skupin. Oba postupy přijímají jen skupiny s jediným společným datem. Shoda vyžaduje, aby oba navrhly stejnou dvojici celých skupin. Všech 18 kontrol reprodukovalo archivované vztahy jednotlivých postupů. `reproduction.csv` · [Výpočet](../turtle_same_day_consensus.py)

| Postup po kroku 75 | Pět starších panelů | Dva nové plné panely | Dvě nové směsi, pouze známé páry | 84 zředěných sestav | Navržené páry na Kaggle |
|---|---:|---:|---:|---:|---:|
| Tělo podle 125 | 129/129 | 8/8 | 0/0 | 511/513 | 36 |
| Hlava a tělo podle 168, jediný den | 319/320 | 54/54 | 3/3 | 481/482 | 22 |
| Shoda obou postupů | 51/51 | 0/0 | 0/0 | 432/433 | 15 |

Zlomky udávají počet správných nově spojených párů vůči počtu všech hodnotitelných nových párů. Každý pár se v daném sloupci započítává jednou. Směsi obsahují po 250 označených a 250 soutěžních fotkách. Ve zředěných sestavách jsme dvanáctkrát omezili velikosti skupin v každém ze sedmi panelů podle rozdělení na soutěži a doplnili skutečné soutěžní fotky do 500. Tyto sestavy sdílejí fotografie s přirozenými panely. `historic_evaluation.csv` · `extra_evaluation.csv`

Patnáct soutěžních párů při shodě obou postupů vzniká třemi sloučeními. Jedna fotka se připojí ke třem a dvakrát se spojí dvě fotky se třemi. Ve zředěných sestavách jsme u těchto velikostí ověřili 45/45 párů devíti želv a 12/12 párů dvou želv. U velikosti 2 + 3 se všechny hodnotitelné příklady objevily až po zředění. Samostatné pravidlo pro hlavu a tělo mělo na přirozených nových panelech širší podporu. V první sadě přidalo 52 správných párů a zvýšilo ARI o 0,00713, ve druhé přidalo dva správné páry a zvýšilo ARI o 0,00031. Pokus 172 porovnává jeho chování při obměně okolních skupin. `analogues.csv` · [Navazující protokol](../172_turtle_stable_head_merges/protokol.md)

Výpočet lze z kořene projektu zopakovat po vytvoření panelů a obrazových vektorů z pokusů 125, 168 a 169.

```bash
python -m experiments.turtle_same_day_consensus historic
python -m experiments.turtle_same_day_consensus extra
python -m experiments.turtle_same_day_consensus summary
```
