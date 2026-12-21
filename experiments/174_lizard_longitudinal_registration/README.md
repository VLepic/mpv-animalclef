# Nezávislé zarovnání ještěřích břich po vynechání celé třetiny těla

Z původních čtyř soutěžních návrhů znovu prošel jediný pár **15283 a 15422**. Jeho přidání k obrazovému základu 59704689 přesně obnovilo již hodnocenou ještěří část odevzdání 58882161 u všech dvojic soutěžních fotek. Pro další odevzdání z tohoto experimentu nevznikla nová predikce. `test_history.csv` · `decision.json`

| Soutěžní fotky | Detektor s nalezenou transformací | Shody uvnitř obou masek | Chyba zpáteční cesty | Potvrzené třetiny první a druhé fotky | Výsledek |
|---|---|---:|---:|---:|---|
| 15209 a 15354 | SIFT | 14 | 0,07 px | 0/3 a 1/3 | Příliš málo nezávislých oblastí |
| 15239 a 15482 | ALIKED | 25 | 1,23 px | 0/3 a 0/3 | Příliš málo nezávislých oblastí |
| 15283 a 15422 | ALIKED | 357 | 0,37 px | 2/3 a 2/3 | Samostatně potvrzeno v obou fotkách |
| 15358 a 15459 | ALIKED | 22 | 42,62 px | 1/3 a 2/3 | Nestabilní celková transformace |

U dvojice 15209 a 15354 vypadají dopředná a zpětná registrace jako vzájemně přesné. Přitom po vynechání každé ze tří částí první fotky chybějí odložené body potvrzující jejich polohu. Obdobně selhává nezávislé rozmístění bodů u dodatečného návrhu jasové textury 15239 a 15482. Prahy a velikosti pásem jsme určili před novým výpočtem. `detector_checks.csv` · `strip_checks.csv` · [Protokol](protokol.md)

## Co filtr změnil v označených odchytech

| Sada | Kombinace 129 před filtrem | Po kontrole pásem | Změna ARI proti HSU | Textura 132 před filtrem | Po kontrole pásem | Změna ARI proti HSU |
|---|---:|---:|---:|---:|---:|---:|
| Kalibrace | 10/10 | 5/5 | +0,08148 | 12/12 | 6/6 | +0,09690 |
| Odložený panel | 13/13 | 3/3 | +0,04677 | 14/15 | 4/5 | +0,05919 |
| Další panel A | 10/10 | 4/4 | +0,06228 | 11/13 | 4/6 | +0,05699 |
| Další panel B | 7/9 | 3/4 | +0,03845 | 8/10 | 3/4 | +0,03845 |

Zlomky počítají správné nově spojené páry ze všech přidaných párů. Nad metodou vzácných bodů 92 přidala přísně filtrovaná kombinace 129 na odloženém panelu a obou dalších panelech celkem **nula** párů. Filtrovaná textura 132 přidala nad 92 **jeden správný pár a dva chybné**. U obou nových chyb se podařilo nezávisle znovu zarovnat body detektoru ALIKED v několika částech dvou odlišných ještěrek. Přesná registrace některých vzorů proto nestačila k rozlišení jedinců. Při samotné kontrole zpáteční cesty bez vynechání pásů prošly na nových A a B u textury 132 celkem čtyři chybné dvojice. Panely A a B jsou oddělené identitami a pocházejí z balearských odchytů. Identita texaských soutěžních ještěrek zůstává skrytá. `evaluation.csv` · `accepted_pairs.csv` · [Původ panelů](../130_lizard_new_recaptures/README.md)

## Jak proběhlo ověření

Pro všechny páry potřebné k dokončení původního sloučení 129 nebo 132 jsme načetli archivované přiřazení bodů LightGlue. Každý detektor jsme posoudili samostatně. Dopřednou i zpětnou transformaci jsme znovu odhadli ze souřadnic. Následně jsme šestkrát vynechali souvislé pásmo podél hlavní osy původní masky. Odložené body musely správně sedět v obou směrech a ležet alespoň 12 obrazových bodů od registračních bodů i od sebe. Každou novou dvojici jednoho navrženého sloučení musel potvrdit alespoň jeden detektor. Při kontrole známého posunu prošly všechny tři oblasti obou stran. Náhodné promíchání přiřazení ani dokonalé zarovnání soustředěné do jedné oblasti přes pravidlo neprošlo. Shody zůstávají výběrem původních modelů z těchto fotografií. `synthetic.csv` · `group_decisions.csv` · [Výpočet na CPU](../lizard_longitudinal_registration.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lizard_longitudinal_registration
```
