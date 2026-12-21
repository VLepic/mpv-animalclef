# Ověření členů skupiny při spojení mloka shora a zprava

Tři přímé shody žlázy na původním holdoutu spojily celé skupiny po dvou a třech fotkách, dvě samostatné fotografie a jednu fotku s dalšími třemi. Všech deset nových párů bylo správných. ARI vzrostlo z **0,47645 na 0,49763**. Při vynechání kteréhokoli jednoho mloka zůstalo zlepšení alespoň +0,00896. Devět z deseti párů patřilo dvěma jedincům mimo původní trénovací galerii MiewID. Použili jsme pravidlo, které vyžaduje souhlas obou modelů žlázy a uvnitř každé spojované skupiny propojení všech fotografií přes hrany s alespoň 48 místními shodami SuperPoint/LightGlue. Skupina s jediným snímkem nepotřebuje další vnitřní důkaz. `evaluation.csv` · `direct_links.csv`

| Hodnoticí sada a základ | Správné / všechny nové páry s pravidlem 48 a souhlasem obou modelů | Změna ARI |
|---|---:|---:|
| Původní holdout, 384 fotek, soutěžní postup | 10/10 | +0,02118 |
| Dřívější doplňková sada, 167 fotek, galerijní základ | 0/0 | 0 |
| Dalších 167 fotek, HDBSCAN | 1/1 | +0,00491 |
| Všech 334 dodatečných fotek, HDBSCAN | 10/10 | +0,01533 |
| Stejných 334 fotek, galerijní základ | 30/30 | +0,04958 |
| Všech 718 fotek, HDBSCAN | 18/19 | +0,01305 |
| Stejných 718 fotek, galerijní základ | 49/59 | +0,03474 |

Na sedmi označených variantách bylo po vyřazení opakovaných dvojic správných 53 z 63 přidaných párů u deseti zvýhodněných jedinců. Sady se překrývají. Nových 167 fotek leží mimo předchozí hodnoticí dotazy 98. Dodatečných 334 fotek pochází od 95 jedinců známých trénovací galerii MiewID. Na nových sadách jsme znovu počítali sousedy obou pohledů a HDBSCAN. Alternativní základ přiřazuje fotku ke galerijnímu jedinci po 48 shodách nebo propojuje zbývající dotazy podle 24 shod. Všechny dotazované fotky jsou z dané referenční galerie vyřazené. Na soutěži a původním holdoutu používáme skutečné skupiny pokusu 63. `added_pairs.csv.gz` · [Protokol](protokol.md) · [Výpočet](../salamander_cross_view_groups.py)

Samotný kombinovaný model by po stejné vnitřní kontrole přidal devět soutěžních párů. Osm z těchto devíti stojí výhradně na tomto modelu. Na původním holdoutu ověřil všech deset správných změn i druhý model. Při vyžadování souhlasu obou v soutěži zůstane jediná dvojice dosud samostatných snímků. Ukládáme ji jako rezervu pro kombinaci s jiným ověřeným zlepšením. Samostatné odevzdání pro ni nyní neplánujeme. `mloci_spojeni_podle_tecek_za_okem.csv` · `manifest.json`
