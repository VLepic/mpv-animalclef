# 60 – Ještěr a adaptér LoRA přímo v MegaDescriptoru

Trénink zahrnul 191 fotografií a 191 zdrojových fotografií použitých jako třídy.
Na 41 ladicích fotkách byla vybrána epocha 1 ze šesti. Adaptér má 98 304 učených parametrů.

Pro kontrolu jsme oddělili 42 dalších zdrojových fotografií. Pro každou z nich hledáme originál podle synteticky změněného obrazu. Pořadí výsledku určuje kosinus embeddingů. Neznámé opakované snímky stejného ještěra mohou v tomto úkolu vystupovat jako různé třídy.

| Encoder | Ladicí MRR | Kontrolní MRR | Top 1 na kontrole | Medián odstupu od nejlepší záměny |
|---|---:|---:|---:|---:|
| Zmrazený encoder | 0.98780 | 1.00000 | 1.00000 | 0.31838 |
| LoRA | 1.00000 | 1.00000 | 1.00000 | 0.40978 |

Samostatné ještěří ARI nelze v těchto datech změřit. Pro soutěž zůstává dřívější obrazové párování.

[Protokol experimentu](../protokol.md) · `training.json` · `adapter.pt` · `split.csv` · [Trénovací skript](../../lora_train.py)
