# Tečky za okem jako vodítko mezi hřbetní a boční fotografií

Na hlavních 384 odložených snímcích přijala registrace teček šest přímých dvojic shora–zprava. Všech šest patřilo stejnému mlokovi. Když jsme však pokaždé spojili celé dvě původní skupiny, vzniklo 30 správných a 33 chybných párů. Doplnění globálních embeddingů přineslo 36 správných a 37 chybných párů. Ani jedna z variant nesplnila předem stanovenou podmínku pro odevzdání. `evaluation.csv` · `votes.csv.gz`

V experimentu 52 vybral kandidáty globální embedding. Tentokrát jsme z teček v automaticky nalezené žluté žláze sestavili mapu jejich poloh. Vyzkoušeli jsme 324 transformací pro každou kombinaci pohledu shora a zprava. Vzájemně nejbližší tečky zpřesnily afinní zarovnání. Změřili jsme také shodu žlutého obrysu a okolní kresby za stejným zarovnáním. U syntetického převrácení s posunem výpočet získal přesnou známou transformaci a korelaci 1,000. V soutěži jsme porovnali všech 115 736 mezihledových dvojic. Na 2 071 dostupných fotografiích příslušných pohledů se podařilo najít alespoň čtyři tečky u 2 042. [Výpočet obrazových shod](../salamander_gland_registration.py)

| Měření na hlavním holdoutu | Globální vzhled | Tečky | Kombinace |
|---|---:|---:|---:|
| Nalezeno z 204 chybějících skutečných párů v užším výběru | 30 | 40 | 64 při sjednocení obou výběrů |
| Průměrná přesnost řazení kandidátů (AP) | 0,0552 | 0,2626 | 0,2754 |
| Správná přímá přijetí / všechna přijetí | 0/0 | 6/6 | 7/8 |
| ARI po sloučení celých skupin, původně 0,47645 | 0,47645 | 0,51494 | 0,52367 |

Učení zahrnovalo 338 fotek 190 jedinců, kalibrace 332 fotek dalších 189 jedinců. Mezi 5 095 zvolenými trénovacími dvojicemi bylo pouze 35 pozitivních. Na kalibraci prošly u teček 3/3 přímé shody, v kombinaci 4/4. Model teček vynechává snímky s nedostupnou kresbou, ostatní modely je mohou vybrat pomocí globální podobnosti. AP je proto měřena na mírně odlišných množinách kandidátů. Na dalších 167 fotkách prošla jen jediná kombinovaná shoda. Byla správná a obě fotografie už patřily do stejné výchozí skupiny. Pouhá vysoká přesnost přímé shody se nepřenáší na členy smíšené skupiny. `scores.csv` · `retrieval.csv` · [Protokol](protokol.md) · [Vyhodnocení](../salamander_gland_evaluate.py)
