# 19 – Mloci a WildFusion

Experiment dokončen 2026-11-18 na původním validačním rozdělení mloků.

WildFusion průměruje dvě izotonicky kalibrovaná skóre. Globální větev používá předtrénovaný MegaDescriptor-L-384 na původním RGB nebo na SAM 3.1 výřezu na černém pozadí. Lokální větev přebírá počet shod SuperPoint/LightGlue na žlutém vzoru z metody D. Používá nejvýše 256 bodů, delší stranu 1024 px a confidence alespoň 0.65. Lokální shody pokrývají všech 635,238 potřebných párů. [Metoda D](05_D_spots_superpoint_lightglue.md)

Kalibrace bez spline interpolace používá pouze 340,983 párů tuning–galerie a tuning–tuning, z toho 909 se stejnou identitou. Pro všechny varianty se používá 1-NN a average-link. Oba prahy se vybírají podle ARI na tuning. Kontroly s jednotlivými kalibrovanými větvemi ukazují vliv kalibrace a přidání globálního skóre. U samotné lokální větve se pro retrieval počítají jen kandidáti s alespoň jednou shodou.

Stejná galerie má 560 referencí, tuning 438 snímků a holdout 390 snímků (113 známých a 277 nových dotazů). SHA256 rozdělení je `edf26cc6651bdb208509f2cc702dd8ac1eb029a612e2cb2ec6cea5e1129c0d03`. Holdout je opakovaně používaný a výsledky mají průzkumný charakter.

| Varianta | Tuning ARI | Holdout ARI | ARI nových jedinců na holdoutu | 1-NN známých | Recall@5 známých | Prahy známý / clustering |
|---|---:|---:|---:|---:|---:|---:|
| D · žlutý vzor + SuperPoint/LightGlue | 0.468147 | 0.489104 | 0.495305 | 38.94% | 39.82% | 48 / 24 |
| D · kalibrované lokální shody | 0.479310 | 0.482836 | 0.485379 | 38.94% | 39.82% | 0.8 / 0.25 |
| Kalibrovaný MegaDescriptor · původní RGB | 0.166578 | 0.102798 | 0.108945 | 0.88% | 7.08% | 0.05 / 0.01 |
| Kalibrovaný MegaDescriptor · SAM RGB | 0.156943 | 0.100112 | 0.104492 | 1.77% | 9.73% | 0.1 / 0.01 |
| WildFusion · původní RGB + D | 0.476757 | 0.477537 | 0.479852 | 38.05% | 39.82% | 0.4 / 0.1 |
| WildFusion · SAM RGB + D | 0.477375 | 0.482836 | 0.485379 | 38.05% | 39.82% | 0.4 / 0.1 |

Prahy původní D jsou počty shod. U kalibrovaných variant jde o skóre na pravděpodobnostní škále.

Tuning vybral **WildFusion · SAM RGB + D** mezi dvěma fúzemi. Na holdoutu má ARI **0.482836**, změna vůči D **-0.006268**. Vybraná fúze i samotné kalibrované lokální shody seskupily snímky holdoutu stejně. Pro soutěžní predikci má podle tohoto měření přednost současná varianta D. Kaggle výsledek je nezměřený.

Běh zopakuje `python tools/run_salamander_wildfusion.py`. `../../outputs/salamander_wildfusion/metrics.json` · `../../outputs/salamander_wildfusion/comparison.csv` · `../../outputs/salamander_wildfusion/tuning_trials.csv`
