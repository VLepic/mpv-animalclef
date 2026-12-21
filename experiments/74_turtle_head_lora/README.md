# LoRA na automatických výřezech želvích hlav

LoRA zlepšila vyhledávání na hlavách nových želv. Na stejných 384 odložených fotografiích zvýšila AP z 0,35572 na 0,38167. Při prahu z ladění se počet přijatých pravých dvojic zvýšil z 393 na 475 a v obou případech bylo přijato nula nesprávných dvojic. Rozhodnutí o sloučení celých skupin však nevyšlo dostatečně přesně pro odevzdání.

| Odložené identity, 384 fotek | AP na hlavě | AP po spojení hlavy a těla | Správné páry při zvoleném prahu hlava + tělo | Nesprávné |
|---|---:|---:|---:|---:|
| Zmrazený MegaDescriptor | 0,35572 | 0,85664 | 1 515 | 3 |
| LoRA na hlavě | 0,38167 | 0,86411 | 1 443 | 3 |

Adaptér učil 98 304 parametrů z 709 použitelných fotek 103 želv. Na 350 ladicích fotkách s hlavou vyšla nejlépe šestá epocha ze šesti. Pro oba encodery vybrala předem určená podmínka průměr podobností hlavy a těla. Při použití na celý holdout přidaly oba encodery stejných pět chybných párů a žádný správný, ARI kleslo o 0,00076. Přidání podmínky shody se sezónním modelem ponechalo původní skupiny.

Na podmnožině z let 2019–2020 se při slučování nic nezměnilo. U 84 snímků z let 2021–2022 se podařilo doplnit 16 správných párů (+0,02945 ARI). Jde o shlukování podmnožiny, na níž se mění velikosti výchozích skupin i nabídka nejbližších spojů. V soutěži by přímé pravidlo přidalo 11 párů a podmínka sezonní shody žádný. Fotografické výřezy pro obě větve jsou totožné.

[Protokol](protokol.md) · `training.json` · `adapter.pt` · `tuning.csv` · `pair_eval.csv` · `evaluation.csv` · [Implementace](../turtle_head_lora.py)
