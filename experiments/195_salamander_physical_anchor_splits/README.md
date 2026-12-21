# 195 · Kdy dvě fotografie z galerie stačí k rozdělení mločích skupin?

**Nad přesným soutěžním řešením 107 stačí přímá pixelová shoda k rozdělení dvou dvoučlenných skupin. Obě už rozdělil pokus 146.** Po 146 zůstávají dva prokázané rozpory, ale dostupné fotografie neurčují úplné rozdělení ani jedné skupiny. Na třech plně označených panelech 187 vyšla změna ARI obou základů přesně nula. Pokus nepřidal kandidáta na Kaggle. `decision.json` · `predictions187.csv.gz`

## Co dokládají soutěžní fotografie

Pravidlo 194 určilo z téměř stejného záběru a místní textury 54 jednoznačných jmen soutěžních fotografií. Při kontrole označených snímků byly správné všechny 54 přísné dvojice od 40 různých jedinců, všechny ze stejného zaznamenaného dne. Při vyhodnocování 195 jsou veškeré fotky aktuálního panelu skryté před označenou galerií. Plně doloženou skupinu dělíme podle přímo ověřených jmen. U trojice se dvěma různými jmény lze přiřadit třetí snímek až po samostatném přísném obrazovém potvrzení. `test_names.csv` · `../194_visual_recaptures/salamander_direct.csv`

| Testové fotografie | Fyzický doklad | Důsledek |
|---|---|---|
| 5302 a 5589 | Snímek 3908 dokládá jedince 3, snímek 4601 jedince 228 | Po 107 přerušen jeden vztah, 146 jej již přerušil. |
| 5404 a 5623 | Snímek 4139 dokládá jedince 69, snímek 4649 jedince 254 | Po 107 přerušen jeden vztah, 146 jej již přerušil. |
| 5335, 5366, 5464 | První snímek odpovídá referenci 4012 jedince 31, poslední referenci 4297 jedince 117. | Pro 5366 jsme porovnali přímo všechny dostupné reference obou identit a oba krajní snímky. Z deseti porovnání neprošlo přísné ani volnější pravidlo. Skupina se zachovala. |
| 5445 a 5568 ve skupině 52 | První snímek odpovídá jedinci 105, druhý jedinci 233. | Chybí fyzické přiřazení ostatních 50 členů. Skupina se zachovala. |

U cíleného dohledání pro 5366 bylo sedm z deseti porovnání nových mimo původní seznam kandidátů 194. Nejvyšší pozorovaná hrubá korelace byla 0,271 při požadované hranici 0,85. Ponechání trojice připouští, že část vztahů je chybná. Libovolné oddělení jedné kotvy by přitom rozhodlo také o jejím vztahu k neznámému snímku. `third_checks.csv.gz` · `trojice.png`

Pokus 153 měl pro velkou skupinu tři jmenované fotografie a řez podle skóre přerušil 100 vztahů. Dvě jeho jména, 5445 jako 105 a 5568 jako 233, nyní potvrzuje fyzická shoda. Přiřazení 5569 k 233 přímá kotva 194 nedoložila. Z dřívějšího pokusu 159 přijala kombinace těla a žláz 5335 jako jedince 31 a 5568 jako 233. U 5366 abstinovaly tělo, kombinace těla a žláz i pravidlo 81. Výběr nejpodobnějšího jména z nepřijatého návrhu by neposkytl podklad pro rozdělení. `earlier_names.csv` · [Řez 153](../153_salamander_anchored_cut/README.md) · [Galerie 159](../159_salamander_pore_gallery/README.md)

## Přenos na fotografie s ověřitelnou identitou

V tabulce počítáme různé přerušené dvojice snímků v rámci každé řádky. Ve směsích lze určit správnost jen tam, kde známe oba konce.

| Sada a výchozí řešení | Panelů | Panelů se změnou | Různé přerušené dvojice | Ověřeno správně |
|---|---:|---:|---:|---:|
| Plné panely 187, po 107 i po 146 | 3 na základ | 0 | 0 | — |
| Směsi 187 po 107 | 6 | 3 | 4 | Bez známých obou konců |
| Směsi 187 po 146 | 6 | 1 | 1 | Bez známých obou konců |
| Podvýběry s větší galerií po 107 i po 146 | 15 na základ | 0 | 0 | — |
| Archivní označené panely 150, první HDBSCAN | 24 | 7 | 6 | 6/6 |
| Nové označené panely s fyzickými referencemi, první HDBSCAN | 6 | 2 | 3 | 3/3 |

Na 24 přirozených panelech 150 stouplo ARI v sedmi případech a nikde nekleslo, s maximem +0,000421. V šesti nových panelech jsme před shlukováním vybrali jednu dotazovanou fotografii z každé ze 45 komponent s dostupnou fyzickou referencí. Zbytek příslušné komponenty byl mimo panel. Do každého souboru jsme doplnili běžné snímky do celkových 689 a od začátku přepočítali původní soutěžní HDBSCAN. Zvýšení zde bylo +0,000508 a +0,000083. Každý panel skutečně obsahoval 45 jednoznačně a správně pojmenovaných fotografií. V obou skupinách panelů dohromady jde o devět různých opravených dvojic deseti skutečných jedinců. Sady znovu využívají část stejných fotografií a zvířat. Přenos na první fázi shlukování proto dokládá přesnost fyzického pravidla pouze v těchto příležitostech. V přesném řešení 146 místní zisk prokázán nebyl. `evaluation.csv` · `summary.csv` · `removed_pairs.csv.gz`

## Reprodukce

Na soutěžních predikcích ověřujeme shodu všech párových vztahů se skutečným odevzdáním 107 a zvoleným CSV 146. Na každé větvi kontrolujeme úplný seznam přerušených vztahů a absenci nově spojených dvojic. Před vytvořením šesti nových přirozených panelů se podařila přesná reprodukce referenčního panelu 150. [Protokol a rozdělení dat](protokol.md) · `panels.log` · `conflicting_groups.csv`

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.salamander_anchor_opportunities
python -m experiments.salamander_anchor_splits
python -m experiments.salamander_anchor_split_audit
```
