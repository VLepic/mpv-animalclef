# 204 · Kolik různých hlav skutečně potvrzuje sloučení skupin želv?

**Na soutěžních základech 75 a 172 nevzniklo žádné nové sloučení.** Ověřili jsme všech 116 403 dvojic mezi 483 použitelnými maskami hlavy z 500 soutěžních fotek. Bez požadavku na podobnost těla nebo stejný bok se objevilo 16 přímých shod štítků přes hranice 15 dvojic skupin. Ani jedna z těchto dvojic skupin neměla dvě shody bez společného snímku. Po přidání druhého obrazového detektoru jsme získali 58 soutěžních dvojic potvrzených hlavou, stejným bokem a tělem. Všech 58 už spojuje samotný základ 75. Pro 204 nemáme kandidáta k odevzdání. `test_group_coverage.csv` · `results.csv` · `akaze_coverage.csv`

## Co musí potvrdit druhý snímek

V 186 vyžadovala geometrie různá data, předvýběr mezi sousedy, disjunktní dny skupin a nejvýše 24 následných vztahů. Zde jsme porovnali každou měřitelnou dvojici v každé populaci bez těchto omezení. Přes všechny role jde o 1 100 384 různých dvojic a 4 371 snímků. Z toho 2 090 dvojic mělo nejméně čtyři prostorově rozlišené kotvy a 860 prošlo také testem nejméně dvou dalších plošek uvnitř masky a kontrolou proti čtyřem posunutým zarovnáním. Transformace dovoluje posun, otočení a změnu měřítka. [Zmrazená pravidla 204](protokol.md) · [Lokální registrace celé populace](geometry.py) · [Původní měření 186](../186_turtle_registered_scutes/README.md)

Přímá svědecká dvojice navíc vyžaduje stejnou odhadovanou stranu hlavy s pravděpodobností alespoň 0,65 na obou koncích a v obou tělových modelech odstup alespoň −0,15 vůči pátému sousedovi obou fotek. Prahy jsme v 204 neupravovali. Skupiny spojíme, pokud jejich bipartitní graf svědků obsahuje dvě dvojice bez společné fotografie a dvě dvojice bez společného dne na dané straně. Alespoň jedna přímá shoda musí překračovat den. Všechny snímky z jednoho dne mohou společně přispět jedním dnem pozorování. Současně nesmí žádná skupina mít druhého partnera se dvěma foto-nezávislými svědky ani rozpor v přesných registračních kotvách 194 proti známým zvířatům mimo posuzovanou populaci. Přijatou změnu počítáme na celých skupinách včetně fotek bez masky. Mírnější kontrola vynechává kalendářní podmínku, ale zachovává odlišné fotografie na obou koncích. [Výpočet svědků, vzájemného párování a ARI](study.py) · `witnesses.csv.gz`

Po 75 má soutěž 171 skupin, z nich 166 má alespoň jednu použitelnou hlavu, 108 alespoň dvě a pět žádnou. Po 172 jde o 165, 160, 107 a pět skupin. Jen 12 skupin v každém základu obsahuje snímky z více dnů. Mezi všemi měřitelnými páry jsme našli 75 přímých shod štítků, 57 s odhadem stejného boku a 47 při současném souhlasu obou tělových modelů. Všech 47 je už spojených. U jedné dvojice skupin s 5 a 3 fotkami se geometrie mezi skupinami zopakovala dvakrát, ale oba obrazy ze dne 9. června 2024 odpovídaly jedinému snímku 15177 z 23. června 2023. Na něm závisí oba důkazy. Přísná galerie 194 nespojila žádný soutěžní obraz se jménem známé želvy, takže na soutěži neposkytla samostatnou kontrolu rozporných jmen. `external_scutes.csv.gz` · `ablation.csv` · `../194_visual_recaptures/turtle_direct.csv`

## Přenos do původních skupin po 75 a 172

Každá populace v tabulce má 500 fotek. Ve směsích při shlukování soutěží všech 500 a při hodnocení používáme pravdu jen pro 250 označených. Sloupec „pravé mimo 75“ počítá všechny známé pravé obrazové vztahy v různých původních skupinách; v závorce jsou počty s hlavovou maskou na obou snímcích. Poslední sloupec počítá správné z hodnotitelných lokálních shod přes hranice skupin ještě před kontrolou těla a odhadnuté strany. Na všech označených panelech je změna ARI po 75 i 172 přesně nula pro vícedenní i čistě fotografické pravidlo. `results.csv` · `ablation_group_options.csv.gz`

| Panel | Hlavy | Pravé mimo 75 (měřitelné) | ARI 75 | ARI 172 | Přímé shody přes hranice 75 |
|---|---:|---:|---:|---:|---|
| 2019–2020 | 455 | 1 315 (912) | 0,74537 | 0,78175 | 0/0 |
| 2021–2022 | 471 | 1 655 (1 283) | 0,76745 | 0,78837 | 3/8 |
| Řídký | 459 | 208 (135) | 0,79172 | 0,79773 | 0/3 |
| Odchyty | 465 | 326 (195) | 0,89187 | 0,89221 | 0/1 |
| Plný | 477 | 976 (813) | 0,87668 | 0,87976 | 0/13 |
| A | 479 | 1 529 (1 130) | 0,81883 | 0,82596 | 2/6 |
| B | 471 | 2 645 (2 054) | 0,67998 | 0,68030 | 1/5 |
| A se soutěží | 476 | 389 (257) | 0,80366 | 0,80544 | 0/0 a 7 neznámých |
| B se soutěží | 484 | 309 (238) | 0,87582 | 0,87582 | 0/2 a 8 neznámých |
| Soutěž | 483 | neznámé | — | — | 16 neznámých |

Na sedmi plně označených panelech bylo z 694 různých přímých geometrických shod 661 mezi stejnými známými želvami. Po odebrání shod uvnitř skupin 75 zůstalo správných jen **6 z 36**. V panelu B by jediný potvrzený pár stejné želvy t243 spojil skupiny 35 a 21 fotek a zvýšil druhové ARI o 0,10601, protože všech 735 přidaných párů je správných. Na plném panelu si naopak dvě různé katalogové želvy t243 a t323 z téhož dne odpovídají čtyřmi kotvami a třemi ploškami. Obě skupiny mají 47 fotek jedné známé identity. Přijetí této samotné geometrické shody by vyrobilo 2 209 chybných párů a snížilo druhové ARI o 0,19595. Oba tělové modely zde dávají výrazně slabý souhlas. `ablation_group_options.csv.gz` · `priklady.jpg`

Z 694 geometrických shod mělo 649 podle katalogu stejný boční pohled. U 618 šlo o stejnou želvu. Obě dvojice s výslovně opačnými boky byly chybné. Zbývajících 43 mělo neurčitý nebo jiný pohled a bylo správně. U 437 svědků se stejnou odhadnutou stranou i tělem zůstalo 434 správných. Dvě ze tří chyb jsou ze stejného dne a mají společný snímek. Na fotografiích t028 z různých období přitom můžeme získat dvě vzájemně nezávislá potvrzení na různých bocích zvířete. První dvojice ukazuje pravý bok na obou fotografiích, druhá levý bok na obou. Přímé porovnávání kresby pravé strany s levou takové potvrzení neposkytlo. `witnesses.csv.gz` · `priklady.jpg`

## Nové přirozené skupiny a oddělení odchytů

Pro další místní úlohu jsme každou celou populaci rozdělili podle skutečných dat na starší a mladší část a v každém období znovu samostatně vytvořili skupiny pomocí archivované přímé tělové LoRA 60, průměrné vazby a původního prahu 0,445. Shlukování vychází pouze z fotografií v daném období. Dvě odložené populace měly opakovaný několika-denní důkaz mezi skutečně různými výstupy shlukování. `independent_periods.csv` · `independent_period_groups.csv.gz`

| Panel, želva | Velikost skupin | Všechny páry svědků | Nejvýše svědků bez společné fotky / dne na každé straně | Nové správné páry | Druhové ARI před → po |
|---|---:|---:|---:|---:|---|
| A, t028 | 26 × 16 | 8 | 3 / 2 | 416/416 | 0,68921 → 0,75560 |
| Plný, t243 | 26 × 21 | 6 | 4 / 2 | 546/546 | 0,77721 → 0,86113 |

Na zbývajících původních panelech, smíšených populacích i soutěži se toto vícedenní sloučení neopakovalo. Samostatná kontrola v sedmi plně označených populacích uměle rozřízla 31 již existujících skupin 75 podle chronologických polovin skutečných dnů. Pravidlo obnovilo pět hranic a všech 1 961 známých vztahů přes ně. V kontrolním střídání jednotlivých fotek bez společného snímku při vynechání kalendářní podmínky prošlo po 75 celkem 35 sloučení s 4 413 správnými a třemi chybnými vztahy. Některé fotografie a identity se mezi panely opakují, tyto součty proto měří rozhodnutí v jednotlivých populacích. Srovnání s přesnými původními skupinami 75/172 prokázalo nulové praktické pokrytí jejich zbývajících soutěžních hranic. `results.csv`

Odložené sezóny, A/B a obě směsi neobsahují identitu použitou k učení či výběru hlavového adaptéru ani k učení či kalibraci párového skóre 168/186. Želvy A a B mají navzájem různé identity. Starší tělová LoRA 60 má jiné rozdělení dat. Žádná hodnocená fotka z devíti držených populací nebyla přímo použita v gradientu 60, u části zvířat však trénink obsahoval jinou fotku stejného jedince a některé hodnocené fotky přímo sloužily k výběru epochy. Obě úspěšné želvy t028 a t243 byly mimo gradienty, ale mají fotografie ve výběru epochy 60. Po vyřazení všech jmen z tréninku a výběru obou adaptérů i párové regrese zůstává na sedmi plných panelech po 6–21 zcela vynechaných identit. Ani zde nedal vícedenní svědek v nově samostatně shlukovaných obdobích měřitelnou změnu. U mírnějšího fotografického pravidla se v sezónách 2019–2020 na 252 takto vynechaných fotografiích obnovilo 156/156 párů. Ve střídavém umělém řezu prokázalo vícedenní pravidlo po obou základech 392/392 správných vztahů mezi zcela odloženými zvířaty A a 182/182 v B. `identity_overlap.csv` · `never_seen_evaluation.csv`

## Odlišný místní detektor

V doplňující diagnostice jsme zamkli druhý detektor AKAZE s binárními popisy MLDB na 384 px a alespoň pěti prostorově odlišnými kotvami. Ověření dalších plošek a všechny skupinové podmínky zůstávají stejné. Na 6 756 různých párech splňujících tělové pořadí a stejný odhadovaný bok nalezl na sedmi plně známých panelech 374 různých přímých svědků. Z nich bylo 371 správných. Nad rámec RootSIFT přidal **83 nových a všech 83 správných**. Mezi nimi je na plném panelu pravá meziroční shoda t441 mezi skupinami 27 × 8. Druhá nezávislá fotografie ji nepotvrdila. Historický tělový model tuto identitu znal. Z 532 měřitelných soutěžních kandidátů po kontrole těla a boku prošlo 42 párováním AKAZE, z toho 11 navíc proti 47 shodám RootSIFT. Ani jedna z 58 různých dvojic po sjednocení detektorů nepřekračuje soutěžní hranici 75 či 172. [Předem zaznamenané podmínky druhé diagnostiky](doplnujici_protokol.md) · `akaze_results.csv` · `akaze_coverage.csv`

## Reprodukce

Z kořene projektu spusťte výpočty nad archivovanými maskami, fixními vektory, členstvím ve skupinách a galerií 194. Pro primární geometrii byl použit výchozí OpenCV 5.0 projektu. Pouze druhý detektor vyžaduje OpenCV 4.12 s dostupným AKAZE. Dočasná instalace odděluje jeho binární modul od ostatních pokusů.

```bash
export PYTHONPATH="$PWD:$PWD/models/lightglue_dependencies"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=2
study=experiments/204_turtle_repeated_scute_merges
/opt/venv/bin/python "$study/geometry.py"
/opt/venv/bin/python "$study/study.py"
/opt/venv/bin/python "$study/audit.py"
/opt/venv/bin/python "$study/independence.py"
/opt/venv/bin/python "$study/examples.py"
/opt/venv/bin/python -m pip install --no-deps --target /tmp/turtle204_opencv4 opencv-python-headless==4.12.0.88
PYTHONPATH="/tmp/turtle204_opencv4:$PYTHONPATH" /opt/venv/bin/python "$study/akaze.py"
```
