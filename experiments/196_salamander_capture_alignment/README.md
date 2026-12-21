# Hustá registrace mločích fotografií pořízených ve stejný den

LoFTR našel **sedm dalších správných párů šesti známých mloků** nad rámec pokusu 194. Spojením obou metod získalo jednoznačnou shodu s fotografií pojmenovaného mloka 60 ze 689 soutěžních fotografií, o šest víc než dříve. Šlo o 60 různých referenčních identit. Žádné dva dosud oddělené soutěžní shluky tak nezískaly nové společné jméno. Výsledek proto nevyžaduje samostatné odevzdání. [Přenos do soutěžních skupin](transfer_README.md) · `transfer_new_names.csv`

| Dvojice ze stejného dne | Porovnáno | Přijato primárním pravidlem | Z toho nové oproti 194 |
|---|---:|---:|---:|
| Oba snímky mají známou identitu | 9 931 | 44 | 7 |
| Jeden známý, druhý soutěžní | 9 861 | 53 | 8 |
| Oba soutěžní | 2 479 | 6 | 3 |

Na známých snímcích bylo správných všech 44 přijatých dvojic od 31 zvířat. Ze všech 351 pravých dvojic pořízených ve stejný den zachytilo pravidlo 12,5 %. Zpřísnění ze dvou na tři samostatně potvrzené oblasti těla zachovalo 34 pravých a žádný chybný označený pár. Všechny tři nově potvrzené soutěžní dvojice už obě výchozí metody spojovaly. `direct_summary.csv` · `direct_matches.csv` · `oznacene_priklady.jpg`

Z 2 077 snímků mělo 2 073 vyplněné datum. Porovnali jsme všechny dvojice z téhož dne napříč 224 dny. Model hledal odpovídající body v obou orientacích narovnaného těla. Polohu každé kontrolované oblasti jsme odhadli z bodů mimo ni a ověřili na jemné a hrubé textuře proti čtyřem posunutím. Identita sloužila až k vyhodnocení. V oddělených otevřených galeriích společné pravidlo 194 a 196 správně pojmenovalo 22 z 264 dotazů s pravou referencí a nepřiřadilo jméno žádnému z 910 dotazů, kterým pravá reference chyběla. Pokud pocházely všechny reference daného zvířete z jiného dne, nerozpoznalo žádný z 228 ověřitelných dotazů. [Protokol registrace](protokol.md) · [Protokol přenosu](transfer_protokol.md) · `transfer_evaluation.csv`

```bash
/opt/venv/bin/python -m experiments.salamander_capture_alignment
/opt/venv/bin/python -m experiments.salamander_capture_audit
/opt/venv/bin/python -m experiments.salamander_capture_transfer
```
