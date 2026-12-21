# Dělení skupin se dvěma až čtyřmi mloky

Na každé ze dvou 694snímkových polovin jsme po opakovaném přidání referenčních fotografií správně odstranili všech 21 navržených vztahů. Pravidlo vyžaduje, aby všechny rozšířené sady fotky oddělily, a ponechá pohromadě páry propojené alespoň 12 místními shodami žluté kresby. Na dvou dalších, částečně překrývajících se označených sadách se ale rozdělila vždy i jedna čistá trojice. Přes všech pět místních sad bylo správných **60 ze 64 různých řezů**. `pairs.csv` · `evaluation.csv`

| Hodnocení | Správně odstraněné / odstraněné páry | Změna ARI |
|---|---:|---:|
| První polovina, 694 fotek | 21/21 | +0,00516 |
| Druhá polovina, 694 fotek | 21/21 | +0,00485 |
| Původní holdout, 384 fotek | 3/3 | +0,00206 |
| Jeho podmnožina mimo galerii MiewID, 273 fotek | 2/2 | +0,00181 |
| Panel s novým shlukováním, 718 fotek | 7/9 | −0,00003 |
| Samostatně shlukovaní jedinci mimo galerii, 589 fotek | 8/10 | +0,00010 |

V soutěžní sadě by se rozpadly tři dvojice a jedna čtyřčlenná skupina. To ruší šest vztahů navíc k šestnácti z pokusu 107. Ochrana při 24 přímých shodách navrhla na soutěži stejný počet řezů, na označených sadách přerušila další správné vztahy. Dodatečný požadavek obrazové neshody z modelu 106 nevybral žádný soutěžní řez. Pro pozdější posouzení je uložené `mloci_deleni_malych_a_strednich_skupin_podle_referenci.csv` s původem a hashem. O přednosti vůči samotnému 107 rozhoduje další ověření na dvou nově sestavených panelech. [Srovnání 109](../109_salamander_density_transfer/README.md) · `manifest.json` · [Předem zapsaný postup](protokol.md) · [Výpočet](../salamander_small_density.py)

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_small_density
```
