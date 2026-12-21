# Dělení skupin želv podle opory uvnitř obou částí

**Po 75 ani po 172 jsme nenašli bezpečný soutěžní řez.** Na sedmi plně označených panelech mělo pět způsobilých skupin alespoň dvě fotografie od každé ze dvou skutečných želv. Tělový model v nich pokaždé našel správnou hranici. Tentýž postup však po 75 přerušil také **975 správných vztahů**. Hlava zabránila většině těchto chyb, přitom zamítla všech pět skutečných hranic. Ve skutečné soutěžní populaci shoda těla a hlavy navrhla tři řezy 2+3. V každém z nich fotografie pocházely z jediného dne a obě části neměly věrohodně shodný boční pohled. `natural_and_test_cut_audit.csv` · `evaluation.csv`

## Přirozené skupiny

Každý panel v tabulce měl 500 snímků. U směsí známe původ 250 fotek, ARI zde počítáme až po zpracování celé populace. Způsobilá skupina má 4–12 snímků a použitelnou hlavu u každého člena. Příležitost znamená úplně označenou skupinu, kde mají dvě odlišné želvy každá alespoň dvě fotky. Poslední dva sloupce ukazují opatrnou diagnostiku s nulovou rezervou, stejným bočním pohledem napříč řezem a bez registrované spojnice štítků přes řez. Kalibrovaná varianta se na obou základech vždy zdržela, protože žádný práh nesplnil podmínky protokolu. [Předem zapsaná pravidla](protokol.md) · `populations.csv.gz`

| Panel | Způsobilé skupiny 75 / 172 | Známé příležitosti 75 / 172 | Správně / chybně zrušené vztahy na obou základech | Změna druhového ARI 75 / 172 |
|---|---:|---:|---:|---:|
| 2019–2020 | 28 / 24 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2021–2022 | 32 / 30 | 0 / 0 | 0 / 6 | −0,00097 / −0,00094 |
| Řídký | 63 / 64 | 4 / 4 | 0 / 0 | 0 / 0 |
| Odchyty | 43 / 43 | 1 / 1 | 0 / 0 | 0 / 0 |
| Plný | 31 / 31 | 0 / 0 | 0 / 0 | 0 / 0 |
| A | 25 / 23 | 0 / 0 | 0 / 0 | 0 / 0 |
| B | 30 / 30 | 0 / 0 | 0 / 0 | 0 / 0 |
| A se soutěžními fotkami | 30 / 31 | 0 / 0 | 0 / 0 | 0 / 0 |
| B se soutěžními fotkami | 30 / 30 | 0 / 0 | 0 / 4 | −0,00179 / −0,00179 |
| Soutěž | 62 / 65 | neznámé | žádný řez | neznámá |

Po 75 bylo na sedmi plných panelech způsobilých 252 z 288 skupin dané velikosti, po 172 jich bylo 245 z 281. V obou případech bylo deset způsobilých skupin smíšených. V pěti z nich byla alespoň jedna želva zachycená pouze jednou. U zbývajících pěti byla nejmenší rezerva těla v pravém řezu +2,31 až +6,95 logitu. Rezerva hlavy byla vždy záporná, od −0,94 do −0,47. Aspoň jeden člen každé z pěti skupin tedy preferoval hlavu jiné želvy před požadovaným vnitřním partnerem. Na obou částech stejného pravého řezu současně nevznikla žádná přímá shoda štítků. `natural_and_test_cut_audit.csv`

Na sedmi plných panelech při nulovém prahu samotné tělo zrušilo po 75 celkem 1 037 vztahů, z toho správně 62. Po 172 to bylo 62 z 983. Tělo s hlavou bez ochrany směru přerušilo tři čisté skupiny a 14 správných vztahů na každém základě. Ochrana směru a registrovaných štítků snížila počet škod na jednu čistou skupinu a šest vztahů. Přísná verze vyžadující přímý důkaz štítků uvnitř obou částí žádnou přirozenou skupinu nerozdělila. `applied_cuts.csv` · `removed_pairs.csv.gz`

## Kalibrace a přenos lokálních řezů

Pro párové rozpoznávání bylo vyhrazeno 451 fotek 67 želv. Z 406 snímků s hlavou jsme použili všech 1 341 pozitivních a 6 248 obtížných negativních párů. Samostatná kalibrace měla 229 fotek 41 dalších želv. Ve 23 způsobilých přirozených skupinách po obou základech nenastala žádná směs dvou identit. V uměle vytvořených lokálních kalibračních skupinách primární pravidlo obnovilo čtyři řezy a všech 18 vztahů odstranilo správně. Tyto čtyři případy pocházely pouze ze tří různých dvojic identit, předem jsme požadovali nejméně pět. Ve všech 86 čistých kontrolách se pravidlo zdrželo. Žádné označené zvíře z ostrého vyhodnocení nebylo v párovém učení, kalibraci ani historické galerii hlavového adaptéru. `calibration.csv` · `identity_audit.csv`

V lokální zkoušce jsme z reálných fotek vizuálně blízkých různých želv sestavili skupiny 2+2, 2+3, 3+3 a 2+4. Vedle nich jsme odebrali stejně velké vzorky jednotlivých známých želv. Na sedmi plných panelech vzniklo 1 575 smíšených zkoušek a 921 čistých kontrol. Jedné dvojici želv i jedné fotce se může věnovat více zkoušek, proto jde o počty případů. V tabulce je předem stanovená nulová rezerva. `local_transfer.csv`

| Pravidlo | Přesně obnovené smíšené skupiny | Chybně rozdělené čisté kontroly | Správně / chybně zrušené vztahy |
|---|---:|---:|---:|
| Tělo | 1 263 / 1 575 | 165 / 921 | 8 421 / 1 083 |
| Tělo a hlava | 98 / 1 575 | 8 / 921 | 556 / 50 |
| Tělo, hlava, shodná strana a kontrola štítků přes řez | 76 / 1 575 | 2 / 921 | 436 / 16 |
| Navíc potvrzené štítky uvnitř obou částí | 4 / 1 575 | 0 / 921 | 26 / 0 |

Ze 76 přesných řezů mělo jen šest doložený více než jeden fotografický den v **obou** oddělených částech. Čtyři přísné úspěchy patřily třem různým dvojicím želv a všechny měly alespoň jednu část z jediného dne. Primární pravidlo obnovilo v samostatných populacích A a B sedm ze 146 a jedenáct ze 147 uměle smíšených skupin. Tamních 120 a 114 čistých kontrol ponechalo pohromadě. V přirozených skupinách A ani B nebyl po nasazení žádný zásah. Rozdíl způsobuje i výběr případů. Lokální zkouška garantuje dvě opakované identity, zatímco v těchto dvou skutečných populacích taková způsobilá skupina vůbec nevznikla.

## Co konkrétně navrhovala soutěžní diagnostika

Oba základy vytvořily tři stejné možné řezy. Každý by odstranil šest vztahů a všechny obrázky v každé pětici byly pořízeny v témže dni. Společná jistota pohledu je nejvyšší z hodnot pro levý a pravý bok, kterou dokážou obě části podložit alespoň jednou hlavou. Minimum pro ochrannou podmínku bylo 0,65. Záznam soutěžní identity nebo skutečného směru pohledu k dispozici nemáme. `soutezni_rezy.jpg` · `natural_and_test_cut_audit.csv`

| Původní skupina | Den | Společná jistota bočního pohledu | Potvrzené vnitřní dvojice štítků v částech | Potvrzené dvojice přes řez |
|---|---|---:|---:|---:|
| 140 | 13. 6. 2023 | 0,085 | 0 a 0 | 0 |
| 56 | 19. 6. 2024 | 0,312 | 3 a 1 | 0 |
| 87 | 24. 6. 2024 | 0,538 | 0 a 0 | 0 |

U skupiny 56 vypadají tři fotografie jedné strany hlavy velmi podobně, stejně tak dvě z druhé strany. Na žádném ze sedmi plných označených panelů ani v jejich lokálních zkouškách se nevyskytl odpovídající návrh 2+3 z jediného dne s rozdílným pohledem a vnitřními štítky v obou částech. Pro skupiny 140 a 87 existovala jediná odpovídající lokální zkouška. Její navržený řez by přerušil šest vztahů jediné známé želvy. Odhad identity jednotlivých soutěžních želv z těchto výsledků neplyne. `competition_analogues.csv`

Původní roční pravidla 96, 97 a 171 nechala všech 18 dotčených vztahů spojeno. Experiment 192 nepracuje s hranicí roku, kontinuitou identifikátoru souboru ani souhlasem dvou globálních celopopulačních rozdělení, jaká testoval pokus 72. Tvoří lokální bipartici uvnitř jedné skupiny. Pro každého jejího člena vyžaduje převahu nejlepšího vnitřního partnera před všemi vnějšími. Ve skupině tří a více snímků ji musí udržet i druhý nejlepší partner. Obě párové regrese se učí samostatně z tělových a hlavových vektorů. Geometrické potvrzení vychází ze čtyř různých kotev RootSIFT a nejméně dvou dalších obrazových plošek podle 186. [Metoda 72](../72_turtle_parent/README.md) · [Roční dělení 171](../171_turtle_year_cut_transfer/README.md) · [Registrované štítky 186](../186_turtle_registered_scutes/README.md)

Historie 28 dokončených odevzdání obsahuje oddělení šesti z 18 zvažovaných vztahů. Zbývajících 12 bylo vždy spojeno. Žádný z předchozích celých želvích rozkladů se s kontrolním řezem všech tří skupin neshoduje. Kalibrované výsledky přesně přebírají vlastní základ. Pokus 192 nepřipravil soutěžní odevzdání. `novelty.csv` · `control_pair_history.csv`

## Reprodukce

Z kořene projektu se používají existující masky, tělové a hlavové vektory, archivovaná rozdělení 75/172 a výchozí lokální rysy 186. Poslední příkaz pouze čte historii odevzdání přes Kaggle API.

```bash
export PYTHONPATH="$PWD:$PWD/models/lightglue_dependencies"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=2
study=experiments/192_turtle_within_group_heads
/opt/venv/bin/python "$study/study.py" all
/opt/venv/bin/python "$study/evaluate.py"
/opt/venv/bin/python "$study/audit.py"
/opt/venv/bin/python "$study/contexts.py"
/opt/venv/bin/python "$study/history.py"
```
