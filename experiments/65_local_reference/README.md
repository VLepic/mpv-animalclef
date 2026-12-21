# Galerie ověřená přes žluté skvrny

Lokální body zlepšily jistotu jednotlivých přiřazení, ale na obou označených sadách nepřinesly podloženou opravu shluků. Na společném holdoutu 384 fotek mělo při všech dostupných referencích šest fotek dost silnou vazbu a všech šest bylo přiřazeno ke správnému jedinci. Na 167 doplňkových fotkách byly správné všechny z 26 přijatých vazeb. Na soutěžních fotkách model přijal 120 hlasů a navrhl odebrat tři vztahy. Variantu jsme neodeslali. `decisions.json`

Pro stejný výběr referencí v simulaci i soutěži jsme dopočítali 327 340 chybějících dvojic veřejně označených fotek. Ve výsledné symetrické matici jsou všechny dvojice z 2 077 fotek bez chybějících měření. Použili jsme stejné deskriptory, váhy LightGlue a minimální jistotu shody 0,65 jako v archivovaném experimentu se SuperPointem. Nový výpočet ověřil implementaci na třech párech proti původnímu matcheru. `pair_scores/train_extra-62089a323bde/manifest.json` · `scores.npz`

Každý kandidát v galerii dostane kosinus MiewID a LoRA a odstup od nejsilnějšího soupeře. Bodová varianta dále používá logaritmus počtu shod skvrn a počet normalizovaný podle dostupných bodů. V šesti trénovacích a šesti kalibračních epizodách jsme oddělili reference a dotazy a vynechali reference celých identit. Pro přijetí hlasu musí práh na ladění dosahovat 98 % přesnosti a přijmout maximálně 2 % fotek neznámých jedinců. Práh vyšel 0,96280 u bodové varianty.

| Sada a plná dostupná galerie | Změna ARI se skvrnami | Výsledek bez lokálních bodů |
|---|---:|---|
| 384 fotek oproti soutěžní mločí metodě 63 | 0,00000 | Dva hlasy, jedno nesprávné přiřazení, žádná změna shluku |
| 167 doplňkových fotek oproti pravidlu skvrn 48/24 | 0,00000 | Dva přidané správné páry jedné identity |
| 689 soutěžních fotek | skryté identity | Pět odebraných vztahů, s lokálními body tři |

Ve čtyřech otevřených scénářích s částí známých identit odebranou byl rozdíl ARI u bodové varianty nulový na obou označených sadách. Společná a doplňková sada mají různé fotky a sdílejí některé identity. Doplňková sada má samostatný základ podle počtu shod s galerií nebo mezi dotazy. `evaluation.csv` · [Protokol](protokol.md) · [Model](../local_reference.py)

```bash
TORCH_HOME=/config/home/.cache/torch PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace python -m experiments.local_reference_cache
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.local_reference
```
