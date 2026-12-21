# 52 – Automatické ověřování mločí kresby za pravým okem

Na pevném holdoutu 384 fotek 208 jedinců jsme zopakovali hledání mezi pohledem shora a zprava s automatickými výřezy. Plný model dal správný bok na první místo u 5 ze 13 dotazů, které měly skutečnou novou shodu mezi kandidáty. Samotné globální skóre uspělo u 2 ze 13. U dalších 143 horních fotek byla správná odpověď odmítnout všechny návrhy. Při pravidle pro 95% přesnost na kalibraci zůstalo mločí ARI na 0,46382. `metrics.json`

## Lokalizace a skórování

Pro každou fotku využíváme existující segmentaci těla a odhad oblasti hlavy. V barevném výřezu hledáme žluté oblasti s tmavými tečkami. Skóre závisí na počtu teček, velikosti, tvaru a poloze vůči odhadované hlavě. Na hřbetním snímku hledáme dvě přibližně souměrné skvrny a pravou určujeme vzhledem ke směru od těžiště těla k hlavě. Na bočním pohledu vybíráme nejvýše skórovanou skvrnu. Šikmý záběr, chybná osa těla nebo špatná maska mohou způsobit záměnu strany. [Lokalizace a geometrie](local.py)

Každou skvrnu normalizujeme podle jejích hlavních os, zvlášť po délce a šířce. Podobné trojúhelníky teček navrhují zarovnání, které hodnotíme počtem vzájemně nejbližších teček, jejich vzdáleností a překryvem obou obrysů. Další příznak měří překryv žlutých značek v širším okolí za použití téhož zarovnání. Fotografickou texturu porovnává RootSIFT s obousměrnou kontrolou shod a afinním RANSACem na normalizovaném výřezu hlavy a šíje. Lokální predikce zpracovaly 1 051 fotek obou pohledů. Z ostatních tří trénovacích a kalibračních snímků dostupné pohledy do tohoto srovnání nespadají.

Měřili jsme i chybu výběru místa. Na 42 různých fotkách z auditu 51 jsme v původních ručně připravených panelech označili přibližný střed a délku pravé skvrny. Automatický střed se dostal do čtvrtiny délky skvrny **na 9 ze 13 horních fotek a na 28 z 29 pravých boků**. Tato malá sada obsahuje dříve nalezené shody a jejich těžké záměny. Anotace slouží jen ke kontrole. V obrázku odpovídá zelený kruh toleranci a červený kříž automatickému středu. `location.jpg` · `location.csv`

## Rozdělení dat a otevřený výběr

Výběr kandidátů je shodný s experimentem 50. Ze 12 míst na fotku je šest vyhrazeno druhému pohledu. V každé dvojici skórujeme směr shora na pravý bok. Experiment využívá 338 trénovacích, 332 kalibračních a 384 hodnocených snímků, vzájemně oddělených podle identity. Archivní globální embedding a výchozí shluky jsou stejné jako dříve. V původní galerii jeho encoderu bylo 95 ze 208 identit holdoutu. Pořadí souborů, datum ani ruční výřezy do skóre nevstupují. [Výchozí experiment](../salamander_crossview_miew/README.md)

Logistická regrese má standardizované vstupy a C = 0,3. Pro hlavní srovnání učíme pouze na navržených kandidátech (1 837 dvojic a 15 pozitivních před filtrem použitelnosti). První verze přidala do tréninku i všechny přehlédnuté pozitivní páry, celkem pak měla 166 pozitivních. Ty ale měly systémově horší globální skóre než vybraná negativa. Po zjištění tohoto zkreslení jsme srovnali model učený pouze na kandidátech, kontrolu bez globálního vstupu a doplnění RootSIFT. Tyto vývojové kroky proběhly na opakovaně používaném holdoutu. `pairs.csv` · [Trénink a vyhodnocení](run.py)

Kalibrace měla 1 801 kandidátů s 23 skutečnými dvojicemi. Práh volíme pro nejvýše skórovaného kandidáta každé horní fotky tak, aby prošly alespoň tři dvojice s nejméně 95% přesností. Žádná varianta tohoto kritéria nedosáhla. Na holdoutu jsme před hledáním nových spojení vyřadili páry uvnitř již vytvořených shluků. Zbylo 2 059 dvojic, z nichž 19 bylo správných. Rozložily se mezi 13 horních fotek, ostatních 143 nemělo mezi kandidáty skutečného partnera z jiného shluku. Všechny varianty s kalibrovaným prahem provedly nula spojení a zachovaly 170 správných a 131 chybných spoluzařazených dvojic. `clusters.csv`

| Model | AP na kalibraci | AP mezi novými kandidáty holdoutu | Správný první bok ze 13 dotazů | Správně v nucené volbě auditu 51 z 19 |
|---|---:|---:|---:|---:|
| Globální skóre | 0,0603 | 0,0068 | 2 | 2 |
| Globální skóre + tečky a obrys | **0,1070** | 0,1305 | 4 | 12 |
| Předchozí model + překryv okolní kresby | 0,0809 | 0,1283 | 4 | 12 |
| Stejný model s pozitivy mimo kandidáty | 0,0116 | 0,0890 | 3 | 18 |
| Pouze lokální geometrie a textura s pozitivy mimo kandidáty | 0,1038 | 0,0902 | 4 | 12 |
| Globální skóre + RootSIFT | 0,0578 | 0,0221 | 3 | 13 |
| Globální skóre + všechny lokální příznaky | 0,1029 | **0,1339** | **5** | 15 |

Doplňková nucená volba mezi správným bokem a jedním známým negativem může přecenit výkon. Zejména varianta s rozšířeným tréninkem uspěla 18× z 19 proti záměně vybrané pro vysoké globální skóre, ale na kalibraci měla nejhorší AP. `audit19.csv`

## Co by udělalo pět nejvýše skórovaných návrhů

Při vynucení pěti návrhů měla varianta teček a obrysu správné dvě z pěti přímých hran na kalibraci i na holdoutu. Tři nesprávné hrany na holdoutu připadly na dotazy bez partnera. Po sloučení celých shluků v jednom průchodu přibylo 8 správných a 13 chybných vztahů. ARI vzrostlo z 0,46382 na **0,47203**. Plný model přidal 8 správných a 14 chybných vztahů, ARI 0,47139. Jde o doplňkový lokální scénář, který v této kalibraci nesplnil požadovanou přesnost. Veřejné skóre obou větví pochází nadále z předchozích odevzdání. `top_five.csv`

Z kořene projektu lze měření zopakovat následujícími příkazy. Vyhodnocení znovu využívá uložené příznaky v pairs.csv. Při změně extrakce je nutné tuto mezipaměť přepočítat.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_gland.extract
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_gland.run
python -m experiments.salamander_gland.check_location
```
