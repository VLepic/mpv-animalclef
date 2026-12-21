# 191 · Kůže za pravou žlázou při různých pohledech

**Nová oblast fotografie nepotvrdila žádné soutěžní sloučení nad 107 ani 146.** Hlavní model v žádném z devíti běhů nedosáhl na oddělených kalibračních identitách 97% přesnosti zahrnující pět správně spojených mloků. Volnější předem určené pravidlo nad 146 měnilo 30 soutěžních vztahů, ale na třech úplných označených panelech chybně spojilo všech 39 různých nových párů. Do fronty nic nepřibylo. `calibration.csv` · `summary.csv`

## Co bylo vidět

Na 1 175 hřbetních a 896 pravostranných fotografiích jsme využili žlázu jako orientační bod pro samostatnou registraci kůže za jejím zadním koncem. Z původních barevných pixelů jsme získali hranice žluté kresby a jemný jasový detail. Obsah žlázy do výřezu nevstupuje. Na hřbetu se hodnotila anatomicky pravá polovina, levá fungovala jako kontrola. Z 81 poloh a změn měřítka vybíráme zarovnání na jedné polovině šachovnicových polí, na druhé měříme kresbu i jasovou texturu a úlohy vyměníme. Pro každý pár vyžadujeme měřitelný překryv obou anatomických stran vůči stejnému pravému pohledu. V syntetické kontrole mělo 31 z 32 vybraných výřezů dostatek pigmentu. Identická i posunutá textura měla medián ověřené korelace 1,000. Po náhodné prostorové permutaci pigmentu byl medián −0,003, u jasového detailu +0,005. `priklady.png` · `coverage.csv` · `synthetic.csv`

Na známých skutečných mezihledových dvojicích vyšla pravá polovina lépe než levá u 23 ze 43 měřitelných dvojic na holdoutu, u 36 ze 74 na panelu 0 a u 54 z 89 na panelu 1. Na soutěži mělo srovnatelnou podporu obou stran 15 683 ze 115 736 možných dvojic (13,6 %). Mnoho bočních záběrů končí krátce za žlázou, což je vidět u archivních obrázků 4027 a 5345. Samotná prokázaná správnost registrace totožných pixelů proto nezaručuje identifikaci v novém pohledu. `laterality.csv` · `ranking.csv`

## Nové vztahy nad oběma výchozími řešeními

U hlavní kombinace registrace a dvou celotělových modelů je počet změn i přírůstek ARI na všech panelech nulový. Tabulka ukazuje slabší předem určenou kontrolu s přímým obrazovým potvrzením každé nové mezihledové dvojice. Správnost na soutěži neznáme. Čísla na jednotlivých označených panelech se mohou opakovat.

| Panel | Správně/celkem po 107 | Δ ARI | Správně/celkem po 146 | Δ ARI |
|---|---:|---:|---:|---:|
| Holdout | 0/8 | −0,00559 | 0/8 | −0,00624 |
| Nový panel 0 | 0/12 | −0,00234 | 0/17 | −0,00364 |
| Nový panel 1 | 3/12 | +0,00030 | 0/15 | −0,00478 |
| Soutěž | 20 dvojic | — | 30 dvojic | — |

Při výběru podle jediné nejsilnější přímé shody, po němž se sloučily celé skupiny, bylo po 146 na plných panelech správně 7 z 215 různých nových vztahů a vzniklo 46 soutěžních vztahů. Na šesti směsích byla při potvrzení každé dvojice správná 1 z 27 známých dvojic a při nejsilnější přímé shodě 1 z 82. Po 107 poskytlo úplné obrazové potvrzení na plných panelech 3 správné z 31 a na směsích 0 z 22. `evaluation.csv` · `changed_pairs.csv.gz` · `direct.csv` · `group_votes.csv.gz`

Po přidání hlavní metody 191 k hlavnímu výstupu 187 se na žádném panelu včetně soutěže nezměnil žádný vztah. Doplňková kontrola zmrazených návrhů 102 našla měřitelný krk u čtyř z 11 správných holdoutových návrhů, z toho jeden splnil volné anatomické pravidlo. Z 21 různých přímých soutěžních návrhů 102 byly měřitelné tři, žádný splnění pravidla nedosáhl. U dřívější soutěžní dvojice skupin s pěti členy z pokusu 103 se ze čtyř přímých důkazů daly obě strany porovnat jen u snímků 5346 a 5342. Ani tady nevyšla kladně obě odložená pole pigmentu a textury. `combined187.csv` · `earlier_candidates.csv` · `earlier_summary.csv`

## Reprodukce

Učení a kalibrace proběhly v devíti děleních 161 na odlišných identitách od těch hodnocených. Pro každý panel hlasují tři modely. Skupiny musejí být jednopohledové, vzájemně nejlepší a každá má nejvýše pět členů. Na plných panelech i směsích se výchozí přiřazení shodovala s archivem 187. Soutěžní skupiny byly ověřeny proti skutečnému odevzdání 107 a zvolenému CSV 146. [Předem daný protokol](protokol.md) · `reproduction.csv`

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m experiments.salamander_neck_registration extract
python -m experiments.salamander_neck_registration measure
python -m experiments.salamander_neck_groups
python -m experiments.salamander_neck_prior_audit
```
