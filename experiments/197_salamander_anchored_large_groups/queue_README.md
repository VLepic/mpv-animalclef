# Odevzdání 197 · rozdělení jedné skupiny mloků podle těla a pigmentu

Pro neděli 13. prosince 2026 od 17:00 UTC do půlnoci je připraven jediný pokus. Archivní rozdělení z experimentu 149 se použije pouze u skupiny 52 soutěžních fotografií, kde si odporují dvě pojmenované obrazové kotvy. Všechna dosavadní odevzdání téhož dne se počítají do denního limitu dvou. Kalibrovaná varianta a varianta založená na dvou jménech zůstávají místními srovnáními. `odevzdani/window.json`

Pokus 200 našel 38 fotografií, mezi kterými žádný ze tří obrazových modelů nepotvrdil jediný pár. U 23 odložených mloků mohly do takové množiny patřit nejvýše dvě fotografie téhož zvířete. Soutěžní skupina ale pokrývá 30 dnů a přenos tohoto pravidla na všechny její jedince je předpoklad. [Měření a citlivost vůči počtu odlišných záběrů](../200_salamander_identity_concentration/README.md)

**Volba předchůdce.** Výchozí potvrzení 59720272 má skóre 0,61171. Proces nejprve vyčká na uzavření kroků 146, 172 a 189. Přechází na předchůdce s přísně vyšším veřejným skóre. Při shodě ponechá dosavadního vítěze. Podle skutečného přiřazení mloků použije export po 107 nebo po 146. Přiřazení želv, rysů a ropušníků převezme přesně z vítězného CSV. Pokud dva dřívější pokusy spotřebují denní limit, okno 197 se uzavře. [Výchozí potvrzení](../107_salamander_density_repeats/odevzdani/kaggle_result.json)

**Offline kontrola.** Kombinace výhry, remízy a prohry všech tří předchůdců dávají 27 scénářů a osm možných výsledných souborů. U každého jsme načetli hotové CSV, porovnali je s příslušným rodičem a nezávisle přepočítali párové vztahy. Vždy mizí přesně stejných 1 289 párů. Přibývá nula. Původní skupina má nově 33 částí a zachovává 37 z původních 1 326 společných párů. Přímá obrazová shoda 5565–5567 přetrvá, dvě různé kotvy 5445 a 5568 se oddělí. Název shluku mění 46 řádků. Všech 2 357 řádků mimo skupinu má shodné označení včetně všech 637 ostatních mloků. Vztahy u neoznačené soutěžní skupiny nemají známou pravdu a přínos pro veřejné skóre zůstává otevřený. `odevzdani/offline_checks.csv`

**Deduplikace.** Osm kandidátů má osm různých SHA-256 a osm různých přiřazení. Otisk počítá shluky každého druhu v pořadí oficiální šablony a identifikuje stejně rozdělené fotografie i po přejmenování shluků. Při přípravě bylo dostupných 28 dokončených odevzdání. Další nezávislé srovnání skutečných párů pouze mezi mloky zjistilo pro variantu po 107 alespoň 325 rozdílných vztahů proti kterémukoli z nich, pro variantu po 146 alespoň 230. Všech osm výstupů se také liší od všech 64 kombinací metod známých před zařazením 197, včetně větví pro pozdější přenos při remíze. `submission_history.csv` · `../179_tied_public_scores/verified_history.csv`

**Kontrola při odesílání.** Seznam osmi přípustných exportů zamyká kombinaci názvu, SHA-256 vítězného rodiče, SHA-256 celého výstupu a otisku všech čtyř druhů. Proces ověří hash proti manifestu a před případným odesláním znovu prověří dokončenou historii. Při probíhajícím hodnocení vyčká. Ekvivalentní výsledek odloží jako `already_scored` a jeho referenční čísla uloží do `odevzdani/duplicate.json`. Pozdější úloha 179 čeká také na krok 197, takže může pracovat s jeho skutečným výsledkem. Simulované API při druhém průchodu po pokusu o odeslání zaznamenalo celkem jedno volání. Poznámka byla prázdná. `odevzdani/queue_candidates.csv`

**Reprodukce offline kontroly z kořene projektu**

```bash
PYTHONPATH=/workspace /opt/venv/bin/python experiments/197_salamander_anchored_large_groups/queue_check.py
```

Skript přepíše dvě kontrolní tabulky uvnitř `odevzdani`. Simulované soubory a účtenky vytváří v dočasné složce. Síťová volání pro kontrolu chování skutečné fronty jsou při simulaci nahrazena lokálními odpověďmi. [Kontrolní skript](queue_check.py)
