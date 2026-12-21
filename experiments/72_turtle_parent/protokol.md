# Opravy historických želvích skupin pomocí fotografie a data

Zachováme modely a prahy z pokusu 71. Použijeme skutečně uložené výchozí skupiny včetně opravy LoRA. Z 384 společných snímků jich 213 pochází z let 2019–2022, tedy po skončení ladění. Pro každou ze dvou dvouletých sad doplníme její snímky o náhodné fotky ze stejných sezón do počtu 500. Doplňkové fotky slouží jen k výpočtu obrazového sousedství. Opravy a jejich vyhodnocení provedeme nad archivovanými snímky. Čtyři výběry dalších fotek měří citlivost ke kontextu.

Úplnou výměnu podle modelu 71 porovnáme s konzervativní opravou. Dvě původní skupiny lze jednou sloučit, pokud je celé spojuje stejný výstup modelu s datem i obrazové kontroly a vytvoří nanejvýš 12 nových párových vztahů. Pro každé sloučení musí všechny fotografie pocházet z jednoho dne. Samostatně vyzkoušíme dělení skupin do 12 snímků. Rozdělení musí být přesně shodné podle obou modelů a odstranit nejvýše 12 párů na původní skupinu. Sloučení a dělení vyhodnotíme odděleně.

Pro plánované odevzdání požadujeme kladný přínos v obou obdobích, správné změny u více jedinců a obdobný rozsah zásahu na soutěžních datech. Ukážeme také rozsah ověření při vyřazení jednotlivých identit. Žádné prahy neladíme na výsledku tohoto měření. Úplné nahrazení považujeme za samostatnou diagnostiku.
