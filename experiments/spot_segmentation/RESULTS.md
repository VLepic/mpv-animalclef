# Pilot segmentace žlutých skvrn a kresby srsti

Navazující pokus porovnává samostatné výřezy jedné skvrny a motivů se 3–5 skvrnami. [Výsledky výřezů](PATCH_RESULTS.md)

Vizuálně opravené masky u mloků udržely **9 správných a 3 chybné spoje**. Archivovaná metoda D našla **12 správných a 0 chybných**. U rysů dalo párování podle středů **1 správný spoj z 30**. Omezení běžných RGB shod na označenou oblast boku našlo 8 správných spojů, všechny u jednoho jedince. Výsledek obou pilotů vedl k ukončení větví před tréninkem a úpravou shluků. Plán · `runs/SalamanderID2025/metrics.json` · `runs/LynxID2025/metrics.json`

## Referenční kontrola

Ověřili jsme SHA256 soutěžního CSV odevzdání **58532464** s veřejným ARI **0,60411**. U stejného holdoutu 1 152 snímků vyšlo celkové ARI **0,44865692**, u 384 mloků **0,45366981** a u 384 rysů **0,36301042**. Na stejných 384 mlocích měla shoda archivované metody D s HSU 120 správných dvojic a jednu chybnou. U spojů samotného HSU bylo 50 správných a 146 chybných. Nový pilot pracuje výhradně s ladicími fotkami a má párové výsledky. `runs/reference.json` · [Záznam odevzdání](../results/08_hsu_full/combined_k80_p512/kaggle_result.json)

Pro každý druh jsme zafixovali dělení podle identit se seedem 2026. Fotky jsou z role tuning a identity chybějí v galerii. Před výběrem jsme podle SHA256 vynechali identické soubory. Každá dvojice má shodný pohled. Hodnotíme všechny kladné dvojice v daném vzorku a nejbližší záporné kandidáty z původních druhových vah MiewID. Práh vybíráme podle maximálního počtu správných dvojic při nejvýše jednom chybném spoji na 100 záporných dvojic v části pro výběr prahu. Při remíze bereme méně chybných spojů a vyšší práh. U obou druhů jsme práh použili beze změny na oddělených identitách. `runs/SalamanderID2025/splits.csv` · `runs/SalamanderID2025/pairs.csv` · `runs/LynxID2025/splits.csv` · `runs/LynxID2025/pairs.csv`

## Mloci

Pilot má 71 fotek 24 jedinců. Pro výběr prahu používá 39 kladných a 229 záporných dvojic, pro vyhodnocení 41 kladných a 249 záporných. Pro anotace jsme vytvořili návrh rozšíření LAB/Otsu pomocí mírnější barevné podmínky. Na anonymních překryvech jsme návrh u 68 fotek přijali, z toho u devíti jsme ručně vymezili oblasti bez navrženého rozšíření. U tří fotek jsme ponechali původní masku, protože návrh zasahoval na tmavou kůži. Táž kresba mohla na hraně odlesku zůstat nejasná. Výsledná varianta má 83 692 změněných pixelů v celém vzorku na škále 384 px. Jde o vizuálně revidované návrhy barevné masky. Jejich přesnost vůči plně ručně obkreslené kresbě jsme neměřili. [Rozhodnutí k maskám](SalamanderID2025_annotations.json) · `runs/SalamanderID2025/annotation_manifest.csv`

RGB varianty mají stejné korespondence archivovaných SuperPoint bodů z nativních výřezů. Přepočet na škálu anotací jsme zkontrolovali podle rozměrů všech 71 výřezů a překryvu bodů u obou pohledů. LightGlue běžel bez autocastu. Rozdíl mezi dávkovou a nativní implementací byl pod tolerancí 0,0001 u zkontrolovaných dvojic. Geometrii jsme ověřili podobnostní transformací RANSAC s tolerancí 5 px při delší straně 1 024 px. Součet jistot omezujeme na jeden příspěvek na skvrnu z obou fotek. RGB kontrola používá místo skvrn buňky mřížky. `runs/SalamanderID2025/coordinate_check_top.png` · `runs/SalamanderID2025/coordinate_check_right.png` · `runs/SalamanderID2025/example_same_1.png`

| Varianta | Správné / chybné spoje při výběru prahu | Správné / chybné spoje při vyhodnocení | Vynechané správné spoje | AP |
|---|---:|---:|---:|---:|
| Archivovaná metoda D | 25 / 1 | **12 / 0** | 29 | **0,5308** |
| RGB a geometrie | 21 / 1 | 13 / 4 | 28 | 0,4323 |
| RGB + LAB/Otsu | 12 / 2 | 9 / 3 | 32 | 0,3614 |
| RGB + revidovaná maska | 12 / 1 | 9 / 3 | 32 | 0,3670 |

Revidovaná maska při rozhodovacím prahu přidala jednu správnou dvojici a jednu původní správnou dvojici ztratila. Čistý počet chyb se také nezměnil. Skóre s podporou alespoň dvou různých skvrn mělo 96 z 290 dvojic proti 90 u původní masky. Největší ztráta oproti D byla u pravého pohledu, kde revidovaná maska zachytila tři z 18 správných dvojic a D sedm. Úprava masky a geometrie společně nepřekonaly archivovaný postup D. `runs/SalamanderID2025/metrics.json`

## Rysi

Pro levý a pravý bok jsme vybrali 47 fotek devíti jedinců. Viditelných bylo aspoň několik skvrn na 39 fotkách. Na nich jsme vizuálně vybrali 779 středů z očíslovaných návrhů vycházejících z lokálního kontrastu. Osm fotek mělo nečitelný nebo nedostupný vzor na boku. Část pro výběr prahu má po kontrole dostupnosti 81 dvojic, vyhodnocovací část 100 dvojic, včetně 30 kladných. Všechny varianty v tabulce používají stejnou dostupnou část. Body mají dva způsoby využití. Buď přímo popíšeme jejich okolí pomocí SIFT a geometricky ověříme vzájemné shody, nebo vážíme korespondence SuperPoint/LightGlue podle vzdálenosti od označených středů. Pro kontrolu stejné oblasti boku používáme RGB body uvnitř obdélníku vymezeného označenými středy. [Vybrané body](LynxID2025_annotations.json) · `runs/LynxID2025/review_01.png` · `runs/LynxID2025/annotation_manifest.csv`

| Varianta | Správné / chybné spoje při výběru prahu | Správné / chybné spoje při vyhodnocení | Vynechané správné spoje | AP |
|---|---:|---:|---:|---:|
| RGB na celém výřezu | 0 / 0 | 0 / 0 | 30 | **0,8100** |
| RGB v označené oblasti boku | 2 / 0 | **8 / 0** | 22 | 0,6403 |
| SIFT v označených středech | 3 / 0 | 1 / 0 | 29 | 0,3233 |
| RGB vážené podle středů | 0 / 0 | 0 / 0 | 30 | 0,3000 |

U RGB na celém výřezu v první části nevyšel práh s kladným počtem správných dvojic a nulou chyb. Řazení dvojic podle skóre bylo na druhé části přesto nejlepší mezi zde zkoušenými lokálními variantami. Samotný kosinus MiewID má na stejné části AP 0,8446. Osm správných RGB spojů uvnitř označené oblasti pochází od jediného rysa. Přesná místa návrhů mohou kvůli rozlišení 384 px a malé čitelnosti kresby kolísat. Současný experiment ověřuje přínos vizuálně vybraných bodů, jejich deskriptorů a párování v této konfiguraci. `runs/LynxID2025/metrics.json`

## Reprodukce

Příkazy znovu připraví oba pevné výběry, označovací podklady a párová skóre. Zapsaná vizuální rozhodnutí obsahují dva soubory s příponou `_annotations.json`. Výpočet používá archivovaná data a checkpointy z pracovního prostředí.

Oba postupy jsme zopakovali se shodnými výsledky a ověřili příslušnost fotek a dvojic k odděleným identitám. Kontrola Ruff prošla a sada `pytest -q tests` má 49 úspěšných testů.

```bash
cd /workspace
export PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace
export TORCH_HOME=/config/home/.cache/torch
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.spot_segmentation.pilot salamander
/opt/venv/bin/python -m experiments.spot_segmentation.mask_review
/opt/venv/bin/python -m experiments.spot_segmentation.matching salamander
/opt/venv/bin/python -m experiments.spot_segmentation.pilot lynx
/opt/venv/bin/python -m experiments.spot_segmentation.lynx
/opt/venv/bin/python -m experiments.spot_segmentation.matching lynx
```
