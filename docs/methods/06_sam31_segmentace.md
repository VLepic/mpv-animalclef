# 06 – Segmentace těla mloka pomocí SAM 3.1

**Datum:** 17. 11. 2026. **Role:** předzpracování variant B, C a D.

**Metoda:** oficiální detektor SAM 3.1 s tri-head backbone; váhy načtené striktně.
Prompty `salamander`, případně `salamander head` / `animal` nebo vizuální rámeček.
Výběr masky podle confidence a barevných indicií, bez použití identity.
Pozadí je černé, ořez s okrajem 2.5 %, výstup lossless PNG.

**Výsledky:** 2077 zpracovaných snímků, 0 návratů k původnímu rámci.
U všech snímků prošla kontrola SHA256 zdroje, zachování popředí, černého pozadí
a zarovnání žlutého vzoru. **IoU není měřeno:** pravdivé pixelové masky nemáme.
Nula návratů neznamená bezchybnou segmentaci každého zvířete.

SAM kód: `eef6839bcfc3458dd52ea80535dc6bd62aea86b1`.
Opakování: `python tools/run_salamander_ablation.py`; kontrola `python tools/check_salamander_masks.py`.
Zdroje: `../../outputs/salamander_ablation/segmentation_manifest.json`,
`../../outputs/salamander_ablation/mask_integrity.json`,
`../../outputs/salamander_ablation/mask_examples.png`.
