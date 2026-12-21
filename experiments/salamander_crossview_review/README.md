# 51 – Co je na mlokovi vidět shora i zprava

V 19 případech z experimentu 50 jsme porovnali fotku označenou jako pohled shora se dvěma fotkami zprava. Jedna patřila témuž mlokovi a druhá jinému jedinci. Při vizuálním čtení bez ID jsme **16× vybrali správnou fotku, 3× ponechali případ otevřený a ani jednou nevybrali záměnu**. Při započtení jen vysoké jistoty šlo o 10 případů od 7 různých jedinců. [Předchozí experiment](../salamander_crossview_miew/README.md)

## Jak vznikly trojice

Toto je všech 19 správných dvojic shora–zprava, které ještě ležely mezi různými výchozími shluky a zachytil je postup se šesti vyhrazenými místy z dvanácti. Pro každý horní snímek jsme mezi jeho kandidáty z jiných shluků vybrali nejvýše skórovaný pravý bok jiného jedince podle původní kombinace MiewID a MegaDescriptoru. Samotné globální skóre dalo přednost správnému boku jen u 2 z 19 trojic. Těžký negativ je podle tohoto skóre záměrně vybraný. [Kód výběru](prepare.py)

Před prohlídkou jsme promíchali pořadí případů i pozici pravé shody A/B (seed 51). Panely zobrazují původní obrazové výřezy bez identifikátorů. Podle viditelné špičky hlavy a šíje jsme připravili ještě zvětšené detaily s tlamou doprava, bez zrcadlení. Stejné pravidlo orientace platí pro oba kandidáty. Před čtením klíče jsme ke každé trojici zaznamenali volbu A/B nebo nerozhodnuto, subjektivní jistotu a rozlišovací znak. Jde o jednorázovou vizuální kontrolu jedním hodnotitelem. [Zaznamenané volby](observations.csv) · `key.csv` · [Souřadnice výřezů](details.py)

## Viditelné znaky

- **Pravá skvrna za okem.** V případu 12 má dozadu mířící úzký žlutý výběžek s tmavými tečkami. Je patrný shora i zprava a záměna ho postrádá. V případu 1 pomohl členěný obrys u předního konce. `detail_3.jpg` · `detail_1.jpg`
- **Poloha dalších skvrn vůči hlavě.** V případu 11 je za hlavou zahnutá řada značek s tmavými středy a dál dlouhý zahnutý pruh. V případech 8 a 15 podporuje volbu směr pruhu u ramene a oválná značka na přední noze. Tyto dva případy sdílejí stejný horní snímek. `detail_3.jpg` · `detail_2.jpg` · `detail_4.jpg`
- **Kdy zůstala pochybnost.** Případy 5 a 18 sdílejí horní fotku 4216. Pravá skvrna je z ní vidět téměř jen hranou, takže velký tmavý otvor viditelný z boku nelze ověřit. U případu 9 mají oba kandidáti tečkovanou plochu za okem a kulaté značky u ramene. Pohled shora skrývá spodní okraj, který by je mohl rozlišit. `detail_2.jpg` · `detail_3.jpg` · `detail_5.jpg`
- **Skutečný úhel záběru kolísá.** V případu 6 má i fotka označená jako horní hlavu zachycenou téměř z boku. Umožňuje srovnat stejné tečky v téměř stejné perspektivě. Takový případ je snazší než dvojice s opravdu kolmými pohledy. `panel_2.jpg`

## Výsledek a jeho dosah

| Jistota před odkrytím klíče | Případy | Správná volba | Různí mloci v kategorii |
|---|---:|---:|---:|
| Vysoká | 10 | 10 | 7 |
| Střední | 4 | 4 | 3 |
| Nízká | 2 | 2 | 2 |
| Nerozhodnuto | 3 | — | 2 |

Všech 19 případů obsahuje 13 různých dotazovacích fotek od 13 mloků. U 11 z nich jsme vybrali alespoň jeden správný bok. Opakování stejné fotky nebo záměny může volbu usnadnit. Pokaždé bylo předem známo, že jedna z možností je správná. Ve skutečné úloze mohou být chybné všechny nabídky. Výběr navíc pokrývá jen 19 z 204 chybějících pravých shod mezi těmito pohledy. Proto z výsledku nelze vyvodit přesnost automatického slučování ani nové ARI.

Pro automatické ověření dává smysl samostatně lokalizovat pravou skvrnu za okem a menší oblast šíje. Srovnat obrys a uspořádání teček ve viditelné části skvrny, poté ověřit rozložení dalších značek směrem k rameni. Když je skvrna vidět jen hranou, vrátit nerozhodný výsledek. Po ručně umístěných výřezech v tomto auditu by první automatický test měl měřit také chyby lokalizace a zahrnout dotazy, které mezi kandidáty žádný správný bok nemají.

## Přehled po dvojicích

| Případ | Shora | Správný bok | Záměna | Volba / klíč | Jistota | Poznámka z prohlídky |
|---:|---:|---:|---:|---|---|---|
| 1 | 5098 | 5097 | 4846 | A / A | vysoká | Za okem má pravá skvrna vykrojenou přední část s úzkým žlutým výběžkem. U B ji přerušují velké tmavé ostrůvky. |
| 2 | 4028 | 4032 | 5055 | A / A | nízká | A lépe odpovídá širšímu zadnímu laloku skvrny. Odlesk na hřbetní fotce maže přední okraj a rozložení teček. |
| 3 | 4510 | 4511 | 4205 | B / B | vysoká | Dlouhý poměrně rovný okraj skvrny za okem a podélná kresba na hřbetě. U A je skvrna hluboce vykrojená. |
| 4 | 4796 | 4795 | 4767 | B / B | vysoká | Široká skvrna vybíhá dopředu k oku. Současně sedí dlouhý žlutý pruh přes šíji a značka na přední noze. |
| 5 | 4216 | 4212 | 3924 | ? / B | neurčitá | Na pravém okraji hlavy je shora vidět jen úzký žlutý lem. Členitější plochu na protilehlé straně nelze jednoduše srovnávat s pravým bokem. |
| 6 | 4720 | 4725 | 4638 | A / A | vysoká | Oba snímky fakticky ukazují hlavu šikmo ze strany. Shoduje se jemná sestava tmavých teček ve žluté ploše i úzká značka nad okem. |
| 7 | 4028 | 4029 | 5055 | A / A | střední | Širší zadní lalok za okem se směrem dopředu zužuje. Značka na horní straně šíje je u B méně patrná. Na dotazu je odlesk. |
| 8 | 4488 | 4489 | 4984 | B / B | vysoká | Za pravou skvrnou hlavy je dlouhý podélný pruh přes rameno a oddělená oválná skvrna na noze. A má na rameni jiný tvar a směr. |
| 9 | 4201 | 4202 | 4205 | ? / A | neurčitá | Oba boky mají tečkovanou skvrnu za okem i oddělené kulaté skvrny u ramene. Shora není vidět spodní členění jejího obrysu. |
| 10 | 4342 | 4339 | 4032 | A / A | střední | Na šíji a přední části hřbetu je víc krátkých nepravidelných značek za sebou. Pro A mluví i větší tečka vzadu ve skvrně hlavy; dotaz je přesvětlený. |
| 11 | 4830 | 4829 | 4027 | A / A | vysoká | Na šíji je zahnutá řada se žlutými očky a tmavými středy a za ní dlouhý zahnutý pruh. U B jsou v tom místě samostatné krátké značky. |
| 12 | 5073 | 5072 | 4715 | A / A | vysoká | Ze skvrny za okem vede neobvyklý tenký tečkovaný výběžek dozadu na šíji. U B je skvrna ohraničená. |
| 13 | 4796 | 4794 | 4767 | B / B | vysoká | Široká tečkovaná skvrna s předním výběžkem a dlouhý samostatný žlutý pruh za hlavou. A nemá tento pruh. |
| 14 | 4642 | 4639 | 4646 | B / B | nízká | B více odpovídá obdélné skvrně s oblými konci. Krátké pruhy na šíji se ale v perspektivě obtížně rozlišují. |
| 15 | 4488 | 4492 | 4984 | B / B | vysoká | Podélná kresba u ramene je těsně za skvrnou hlavy. U A vede nápadná žlutá značka na hřbetě napříč. |
| 16 | 4028 | 4027 | 5055 | B / B | střední | Krátká zahnutá skvrna vedle malé skvrny na šíji a členění zadního laloku za okem podporují B. Část dotazu je lesklá. |
| 17 | 4796 | 4790 | 4767 | B / B | vysoká | Velká tečkovaná skvrna za okem s úzkým pokračováním k oku a samostatný dlouhý žlutý pruh za hlavou. |
| 18 | 4216 | 4215 | 3924 | ? / B | neurčitá | Pravý okraj hlavy je vidět shora velice šikmo. Otvor uvnitř boční žluté plochy nelze v dotazu bezpečně ověřit. |
| 19 | 5031 | 5032 | 4885 | A / A | střední | Malá oddělená žlutá tečka těsně za hlavní skvrnou a členění dalších značek za ní podporují A. Bok trupu zakrývá palec. |

## Panely pro vlastní kontrolu

| Případy | Původní výřezy | Zvětšená hlava a šíje |
|---|---|---|
| 1–4 | `panel_1.jpg` | `detail_1.jpg` |
| 5–8 | `panel_2.jpg` | `detail_2.jpg` |
| 9–12 | `panel_3.jpg` | `detail_3.jpg` |
| 13–16 | `panel_4.jpg` | `detail_4.jpg` |
| 17–19 | `panel_5.jpg` | `detail_5.jpg` |
