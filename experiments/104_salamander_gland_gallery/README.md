# Potvrdila by pojmenovaná galerie spojení dvou pětičlenných skupin?

U sledované soutěžní dvojice skupin nezískala žádná z deseti fotek dost silnou vazbu ke známému jedinci ze stejného pohledu. Platilo to i pro volnější pravidlo s jedinou referencí při použití všech označených snímků. U dvojice proto chybí nezávislé potvrzení jména i důkaz, že jde o různé jedince. Spojení by přidalo 25 vztahů, k odevzdání jsme ho nepřipravili. `target_group_audit.csv`

Na celé soutěžní sadě přijalo pravidlo s jedinou referencí 176 hlasů přiřazených ke 175 různým jménům. Přísnější dvě reference daly 74 hlasů pro 73 jmen. U čtyř vzájemně nejlepších mezihledových návrhů z modelu žlázy byly při jednotné vnitřní kontrole skupin pojmenované obě strany volnějším pravidlem. Všechny čtyři dvojice měly různá přidělená jména. Žádné pravidlo potvrzující obě strany stejným jménem nezměnilo soutěžní skupiny. `gallery_metrics.csv` · `evaluation.csv`

| Označený výběr | Správná přijetí při jedné referenci | Správné / všechny nově spojené páry při jedné referenci |
|---|---:|---:|
| Původní holdout, 384 fotek | 37/39 | 0/0 |
| Výběr s vyhrazenými referencemi, 384 fotek | 129/132 | 6/6 |
| Druhý výběr, 385 fotek | 122/124 | 7/7 |
| Třetí výběr, 386 fotek | 122/124 | 3/4 |

Tři doplňkové výběry dohromady obsahují 646 různých dotazovaných fotografií. Po vyřazení opakovaných dvojic přidala plná galerie 15 správných párů čtyř zvířat a jeden chybný. Omezení na reference pořízené před datem dotazu přidalo devět správných párů a jeden chybný. Při požadavku na dvě referenční fotografie zůstaly ve všech případech předchozí skupiny. Vyhodnocení používá původní obrazové modely a předem stanovené prahy, soutěžní jména jedinců nejsou k dispozici. `episodes.csv` · `added_pairs.csv.gz` · [Postup](protokol.md) · [Výpočet](../salamander_gland_gallery.py)
