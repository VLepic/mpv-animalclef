# LoRA a MiewID přiřazují fotky ke známému jedinci

**Výsledek na Kaggle** · Veřejné ARI 0.60948 · [Odevzdání 59514700](kaggle_result.json)

U každé fotky hledáme stejnou identitu v galerii oběma modely. Teprve pokud se shodnou a splní kalibrovaný práh jistoty, může fotka hlasovat pro sloučení svého shluku s jiným. Kontrola používá stejné pravidlo s MiewID a zmrazeným MegaDescriptorem. [Pravidlo a podmínky výběru](protokol.md) · [Implementace](../lora_consensus.py)

| Druh | Výchozí ARI | MiewID a zmrazený model | MiewID a LoRA | Přidané páry LoRA na holdoutu, správné / chybné | Přidané páry LoRA v soutěži |
|---|---:|---:|---:|---:|---:|
| `lynx/evaluation.csv` | 0,37264 | 0,37322 | 0,37480 | 26 / 0 | 0 |
| `salamander/evaluation.csv` | 0,46382 | 0,46382 | 0,46382 | 0 / 0 | 0 |
| `turtle/evaluation.csv` | 0,75985 | 0,76551 | 0,77019 | 44 / 0 | 24 |

V každém řádku je 384 odložených fotek. U želv se 44 správných dvojic rozdělilo mezi tři jedince po 20, 16 a 8. Na soutěžních datech se spojily skupiny 12 a 2 fotek. Všech 24 nových vztahů proto pochází z jediného sloučení. U mloků kalibrace nenašla dost přesné pravidlo. Ještěrům chybí označená galerie pro tento postup.

Odevzdání **59514700** změnilo pouze želví část výchozího CSV 58883201. Veřejné ARI **0,60948** zůstalo na stejné zobrazené hodnotě. Skóre samo neurčuje správnost navrženého sloučení. Samostatná oprava želvích shluků pomocí LoRA v experimentu 60 získala **0,60979**. [Výsledek Kaggle](kaggle_result.json) · `autonomous.csv` · [Výsledek samotné LoRA](../60_species_lora/README.md)
