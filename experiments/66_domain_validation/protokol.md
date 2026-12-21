# 66 – Nakolik označený holdout připomíná soutěžní fotografie

Z původního zmrazeného MegaDescriptoru se pokusíme poznat trénovací a soutěžní fotky stejného druhu. Vstupem je výhradně embedding ze stejného zpracování obou sad. Pět foldů oddělíme po skutečných trénovacích jedincích a po predikovaných soutěžních skupinách. V každém foldu se standardizace a logistická regrese učí ze zbývajících snímků. Podíl skóre obou domén pro každý odložený snímek převedeme na váhu oříznutou do intervalu 0,1 až 10.

Zpětně porovnáme váženou změnu ARI s již známým dopadem dřívějších izolovaných odevzdání. Váha dvojice fotek je součinem individuálních vah. Nevážený výpočet musí přesně obnovit standardní ARI. Podíl efektivních pozorování i citlivost změny na vynechání identity zaznamenáme pro každý druh a pokus. Schopnost poznat doménu sama nezaručuje stejnou četnost jedinců ani stejné pravé shlukování na veřejném leaderboardu. Jde o zpětný audit a místní pomůcku při výběru dalšího kandidáta.
