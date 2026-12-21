# Dvě souběžné kontroly experimentu 52

## Čtyři chyby lokalizace na horních snímcích

Při samostatné kontrole snímků a detekovaných kontur subagent popsal následující příčiny. Vzdálenost je uvedená v délkách cílové skvrny, původní tolerance byla 0,25. `../salamander_gland/location.csv` · `../salamander_gland/location.jpg`

| Snímek | Chyba | Interpretace |
|---:|---:|---|
| 5098 | 3,57 | Detekce zachytila skvrnu na trupu daleko za hlavou. |
| 4720 | 0,71 | Na šikmém záběru vyhrála sousední menší skvrna směrem k čenichu. |
| 4488 | 0,43 | Kontura spojila pravou skvrnu s přední sousední žlutou plochou a posunula společný střed. |
| 4342 | 0,62 | Malá vybraná plocha leží mezi cílem a osou hlavy. Silný odlesk ztěžuje rozlišení pigmentu. |

Pro regresní kontrolu se hodí obrys pravé i levé skvrny, aby šlo rozlišit chybu výběru místa od posunu těžiště. Těchto 13 již prohlédnutých snímků může ověřit opravu konkrétních chyb. Pro odhad přenosu opravy budou potřeba jiné snímky.

## Tři falešné hrany ve vynucených pěti návrzích

U metody založené na tečkách a obrysu byly chybné přímé hrany 5266–5097, 4167–4487 a 4268–4951. Ve všech třech případech dotaz postrádal mezi kandidáty správného partnera a sloučení shluků o velikostech 4 a 1 vytvořilo čtyři chybné vztahy. Další chybný vztah přidala správná přímá hrana 4201–4202, protože ve výchozím shluku byl také mlok jiné identity. Tím vzniklo všech 13 chybných vztahů. Pro rozhodování o nasazení má smysl sledovat jak falešná přijetí u prázdných dotazů (zde 3/143), tak důsledky pro celé shluky. `../salamander_gland/top_five.csv` · `../salamander_gland/clusters.csv`
