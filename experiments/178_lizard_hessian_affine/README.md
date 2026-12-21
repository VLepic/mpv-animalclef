# Hessian-Affine na břišních kresbách ještěrek

Skutečný detektor Hessian-Affine na odložených odchytech fungoval slaběji než předchozí vyhledávání podle SIFT. Kombinace obou popisů po kalibraci přidala na původním holdoutu a dvou dalších populacích **šest správných dvojic z osmi**, v soutěži nepřidala žádnou. U všech čtyř dosud zvažovaných soutěžních párů chyběla nová prostorová shoda. Další ještěří odevzdání jsme nevytvořili. `evaluation.csv` · `changed_pairs.csv` · `decision.json`

## Hodnocení na jiných jedincích

Každý řádek obsahuje 274 fotografií, 205 různých jedinců, 96 pravých odchytových dvojic a celkem 37 401 možných párů. AP je průměrná přesnost pořadí všech dvojic. Dva pravé sloupce uvádějí počet správných nově spojených párů ze všech nově spojených párů vůči stejnému HSU.

| Sada | AP SIFT 127 | AP Hessian-Affine | AP obou | SIFT 127, správné / přidané | Oba, správné / přidané |
|---|---:|---:|---:|---:|---:|
| Kalibrace | 0,12987 | 0,10671 | 0,13959 | 5/5 | 3/3 |
| Holdout | 0,17416 | 0,08162 | 0,18582 | 6/6 | 2/2 |
| Další odchyty A | 0,27294 | 0,13299 | 0,24556 | 9/9 | 3/4 |
| Další odchyty B | 0,18153 | 0,13089 | 0,19260 | 1/5 | 1/2 |

Z osmi hodnocených změn kombinace byly čtyři také v již zkoušené metodě 92. Ze čtyř navíc byly dvě správné a dvě chybné. ARI kombinace proti HSU vzrostlo o 0,03146, 0,04457 a 0,01107 na třech odložených populacích. Samotný Hessian-Affine měl na špici kalibrace dva správné návrhy dvou jedinců, třetí byl chybný. Žádný práh splňující požadavek alespoň tří správně dotčených jedinců a 95 % přesnosti nevyšel. Kombinace obou detektorů měla kalibrační práh 0,92477. Nejlépe hodnocená dosud oddělená dvojice soutěžních skupin dosáhla 0,32582. `ranking.csv` · `cuts.json` · `proposals.csv.gz`

## Přímé prověření soutěžních dvojic

V prostoru soutěžních snímků mělo alespoň čtyři polohově slučitelné hlasy 1 171 z 37 401 dvojic. Všechny čtyři návrhy pokusů 129 a 132 skončily pod tímto minimem. Geometrické potvrzení bez regrese na trojici odložených sestav podpořilo při třídění změn 129 celkem 11 správných párů z 12 a při třídění 132 celkem 12 správných ze 13. U obou postupů se na soutěžních skupinách zachovala celá výchozí ještěří predikce 59704689. `confirmation.csv` · `history.csv`

U těchto čtyř soutěžních párů jsme navíc vyzkoušeli přesné porovnání všech deskriptorů první fotky se všemi deskriptory druhé. Tato doplňková kontrola vznikla po vyhodnocení populačních hlasů. Po podmínce vzájemného nejbližšího souseda a Loweova poměru nejvýše 0,8 v obou směrech zbyla jedna přímá shoda u 15209–15354, dvě u 15239–15482, dvě u 15283–15422 a žádná u 15358–15459. Pro způsobilé sloučení jsme vyžadovali šest oddělených geometrických shod. Ani žádný označený odložený návrh tuto podmínku nesplnil. V ověřovaných dvojicích tak přímá varianta neposkytla podklad pro další odevzdání. [Samostatný protokol](protokol_primeho_overeni.md) · `direct_pair_checks.csv` · `direct_evaluation.csv`

## Detektor, index a reprodukce

Použili jsme pyhesaff 2.2.0 s afinní i rotační adaptací a jeho 128rozměrné SIFT deskriptory, které převádíme na RootSIFT. Původní postup 127 používal OpenCV SIFT ve třech uměle nakloněných pohledech. Obě metody využívají automatickou masku břicha a vlastní populační a geometrické vyhodnocení projektu. HotSpotter byl inspirací pro porovnání lokálních oblastí napříč fotografiemi. [Implementace Hessian-Affine](https://github.com/Erotemic/pyhesaff) · [Vydání použité v tomto pokusu](https://pypi.org/project/pyhesaff/2.2.0/) · [Protokol a srovnávací podmínky](protokol.md)

Vyhodnotili jsme 384 trénovacích snímků a pět dalších sestav po 274. Z jejich vzájemně oddělených označených identit pocházejí odchyty balearských ještěrek. Soutěž obsahuje jiný druh, ropušníka texaského. Na 274 soutěžních snímcích zůstalo po kontrole elipsy vůči masce celkem 87 860 deskriptorů, od 101 do 384 na fotografii, s mediánem přibližně 330. V každé sadě jsme pro 128 předem vylosovaných deskriptorů ověřili přibližné hledání Faiss IVF proti úplnému hledání mezi všemi jejími deskriptory. Při průchodu 32 z 512 seznamů souhlasil první jiný snímek u 761 ze 768 dotazů. Všech 768 referenčních vzdáleností šesté různé fotografie bylo v chybě do 0,01. Pro každou z šesti sad jsou uloženy výsledky auditu. Na původních panelech jsme přesně obnovili předchozí kalibrační práh i přiřazení metody 127. `test_coverage.csv` · `test_index_audit.csv` · `reproduction.csv`

Výpočet běžel na CPU. K balíčkům projektu jsme přidali následující tři balíčky do samostatného adresáře. Použili jsme Python 3.12 a datové archivy z pokusů 90 a 130. Kontrolní součet SHA-256 použitého linuxového wheelu pyhesaff je `76880807d287de9fec756832a1cec81f2cd19b914df2e555ca5cc1bbdf2cd6c7`. [Popis a hlasování](../lizard_hessian_affine.py) · [Vyhodnocení](../lizard_hessian_affine_eval.py) · [Přímá kontrola](../lizard_hessian_direct.py)

```bash
features_site=/config/home/.cache/animalclef178/site
python -m pip install --only-binary=:all: --no-deps --target "$features_site" pyhesaff==2.2.0 ubelt==1.4.0 faiss-cpu==1.12.0
export PYTHONPATH="$features_site:/workspace" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for step in features votes geometry; do
    python -m experiments.lizard_hessian_affine "$step" fit cal holdout test fresh130a fresh130b
done
python -m experiments.lizard_hessian_affine_eval
python -m experiments.lizard_hessian_direct
```
