# Změna skupiny mloků potvrzená dvěma ze tří adaptérů

**Výsledek na Kaggle** · Veřejné ARI 0.61493 · [Odevzdání 59740898](odevzdani/kaggle_result.json)

Přesná shoda alespoň dvou tréninků na členství všech výsledných skupin získala na třech odložených sadách **+0,01925, +0,04474 a +0,04475 ARI**. Citlivost jsme změřili i u jedinců mimo galerii a po vrácení libovolné jedné změněné komponenty. Na skutečných soutěžních fotografiích by se změnilo 34 komponent. Přibylo by 11 párových vztahů a 90 by ubylo. Kontrola 147 dopadla kladně na všech šesti smíšených panelech. Odevzdání je naplánované na 12. prosince od 08:00 UTC. [Měření](evaluation.csv) · `test_predictions.csv` · [Ověření na smíšených panelech](../147_salamander_mixed_panels/protokol.md)

| Panel | Správně přidané páry / přidané | Správně rozpojené páry / rozpojené | Změna ARI mimo galerii | Nejméně po vynechání jedné změny z celého panelu |
|---|---:|---:|---:|---:|
| První, 689 | 12/15 | 88/98 | +0,02551 | +0,01395 |
| Druhý, 689 | 26/36 | 112/123 | +0,03873 | +0,04059 |
| Původní holdout, 384 | 11/13 | 30/30 | +0,04116 | +0,02935 |

Obecné pravidlo shody dvou ze tří jsme zvolili po pokusu 145, v němž jeden z tréninků na původním holdoutu hlasování vynechal. U stejných tří modelů proto místní sady opakovaně sloužily k vývoji. Kontrolní varianta se shodou všech tří přesně obnovila přiřazení z 145 i 144. Při většinovém hlasování se dvě přijaté komponenty nikdy nepřekrývaly. Další ověření mění složení panelů a znovu počítá všechny skupiny. `decision.json` · `changed_pairs.csv` · `leave_one_out.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_component_majority
```

Po předchozích výsledcích fronta vybere nejsilnější potvrzené odevzdání. Když obsahuje mločí změnu 107, použije všech 34 změn. Jinak převádí na obrazový základ 63 celkem 33 kompatibilních změn. U všech 12 možných složení ostatních druhů je ověřený obsah, popisný název a kontrolní součet. [Měření společného ARI](../148_salamander_joint_ari/README.md) · `mloci_podle_shody_tela_a_skvrn.csv` · `s_opakovanou_hustotou/mloci_opakovana_hustota_a_shoda_tela_a_skvrn.csv` · `odevzdani/window.json` · `odevzdani/offline_checks.csv` · `odevzdani/queue.log`
