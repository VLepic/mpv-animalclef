# 18 – Rysi: fine-tuning LightGlue se zamraženým ALIKED

**Datum:** 2026-11-18. **Stav:** změřeno.

**Metoda:** z původního LightGlue se dotrénují pouze poslední tři transformerové bloky (6–8) a finální přiřazovací vrstva. ALIKED-n16 i validační MegaDescriptor zůstávají pevné. Základní WildFusion, body, předvýběr top 100, confidence 0.65 a pravidla kNN/clusteringu jsou shodná s metodou 15.
**Trénovací data:** pouze původní galerie 1256 obrázků / 47 identit; 1256 dvojic na epochu, vyvážené identity. Druhý pohled vzniká známou homografií (rotace ±15°, scale 0.85–1.15, posun 6 %, perspektivní posun rohů 3.5 %) a změnou jasu/kontrastu, grayscale/JPEG či zakrytím. Ztráta učí skutečné bodové shody podle transformace, nikoli domnělé shody podle identity. Pro loss se používá maska z pixelů SAM výřezu s hodnotou >2, erodovaná jádrem 5×5 pixelů; pozadí a umělá hrana se ignorují. Dvojice s méně než osmi pravdivými shodami se přeskočí.
**Loss a optimalizace:** vyvážená NLL shod / nepřiřazených bodů, pozitivní odchylka <3 px, negativní >6 px, pásmo mezi nimi se ignoruje. FP32, AdamW LR 1e-05, warmup 20 update a cosine plán na 6 epoch do 0.2 původního LR, accumulation 4, max. 6 epoch, patience 2, seed 2026.
**Výběr:** dokončeno 4 epoch; nejlepší dotrénovaná epocha 2. Každá epocha dostává novou kalibraci a prahy pouze z původního tuning (643 snímků). Holdout 1058 (388 známých / 670 nových) se použil jednou po výběru nejlepší dotrénované epochy.

| Varianta | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |
|---|---:|---:|---:|---:|
| Současný WildFusion | 0.576531 | 0.256092 | 85.57 % | 87.11 % |
| Původní váhy LightGlue, FP32 kontrola | 0.566750 | 0.262917 | 85.57 % | 86.86 % |
| WildFusion + dotrénovaný LightGlue | 0.611066 | 0.279185 | 85.05 % | 84.02 % |

**Výsledek:** změna holdout ARI **+0.023093**; výběr mezi porovnávanými variantami podle tuning: **finetuned**.
**FP32 kontrola:** původní a dotrénované váhy se navíc porovnávají ve stejné plné přesnosti; změna ARI samotných vah proti FP32 kontrole **+0.016267**. Kontrola má stejné body, kandidáty a tuning. Původní reference používá AMP; nový matcher přešel do FP32 po numerické kontrole.
**Kontroly:** ALIKED zůstal bitově stejný a bez gradientů; zamražená část LightGlue je shodná podle SHA256. Stejná galerie, tuning, holdout i kandidátní páry; soutěžní test nevstoupil do tréninku, kalibrace ani volby checkpointu. Dávkový matcher je ověřen proti nativnímu LightGlue pro nový checkpoint.
**Ostatní datasety:** mloci žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback. Dosavadní submission se skóre 0.36236 je zachovaný; nové Kaggle skóre tohoto kandidáta nemáme.
**Omezení:** jedna konfigurace/seed, opakovaně používaný holdout; syntetická homografie nepokrývá všechny skutečné deformace zvířete.
**Reprodukce:** `python tools/run_lynx_lightglue_finetune.py --detach`; dokončené epochy i párové shody mají obnovitelnou cache.
**Artefakty:** `../../outputs/lynx_lightglue_finetune/metrics.json`, `../../outputs/lynx_lightglue_finetune/history.csv`, `../../outputs/lynx_lightglue_finetune/best.pt`, report.
**Zdroje:** [LightGlue](https://github.com/cvg/LightGlue), [geometrický dohled a NLL v Glue Factory](https://github.com/cvg/glue-factory).
