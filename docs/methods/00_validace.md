# Společná validace a metriky

**Datum:** 17. 11. 2026. **Seed:** 2026. Prahy se vybírají na tuning, měření
se provádí na holdout; soutěžní test nemá dostupné pravdivé identity.

| Dataset | Galerie | Tuning | Holdout |
|---|---:|---:|---:|
| LynxID2025 | 1256 | 643 | 1058 |
| SalamanderID2025 | 560 | 438 | 390 |
| SeaTurtleID2022 | 3066 | 2915 | 2748 |

Mloci: 113 známých a 277 nových holdout dotazů. Nové identity tuning/holdout
jsou oddělené od galerie i od sebe. Stejné datum jedince a přesně shodné
původní embeddingy zůstávají ve stejné části. Varianty A–D používají týž split.

- **ARI:** správnost seskupení všech dotazů, nezávislá na názvech clusterů.
- **Accuracy známých:** správná identita nejbližší reference; pouze známé dotazy.
- **Recall@5 obrázků:** správná identita mezi pěti referenčními obrázky.
- **Kaggle:** skóre skrytého soutěžního testu, zaznamenané zvlášť.

SHA256 splitu: `edf26cc6651bdb208509f2cc702dd8ac1eb029a612e2cb2ec6cea5e1129c0d03`.
Opakované použití holdout je průzkumné. Překryv s předtrénováním nebyl auditován.
Zdroj: `../../outputs/baseline/split_manifest.csv`.
