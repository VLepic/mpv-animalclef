# Výsledky na veřejném žebříčku Kaggle

Skóre ARI se vztahuje na všechny čtyři druhy. Obě větve vycházejí ze stejného výsledku 0,60948. Umístění odpovídá veřejnému žebříčku v době prezentace.

| Varianta | Veřejné ARI | ID odevzdání |
|---|---:|---|
| [Bez využití pořadí](../experiments/172_turtle_stable_head_merges/README.md) | **0,61781** | [59762384](../experiments/172_turtle_stable_head_merges/odevzdani/kaggle_result.json) |
| [S využitím pořadí fotografií mloků](../experiments/salamander_boundary/README.md) | **0,76965** | [58883188](../experiments/salamander_boundary/kaggle_result.json) |

## Průběh experimentů

Kontrolní součty SHA-256 označují původní soubory CSV. Fotografie, skryté identity a soutěžní CSV nejsou součástí repozitáře.

| Varianta | Veřejné ARI | ID odevzdání | SHA-256 |
|---|---:|---:|---|
| MegaDescriptor baseline | 0.17398 | 58450810 | `2ff1fd7da1480e670c8f6321d7229ae630fb94d1b317f50bc145a32e309b88fc` |
| Žluté skvrny a lokální shody pro mloky | 0.27383 | 58467820 | `ea3f295133f83fc450e554cb199d928c9a975d9c461ea83ee338034e3b421f26` |
| WildFusion pro rysy a lokální shody pro mloky | 0.36236 | 58482708 | `03747555723f92e1d25f98b6ef99e6f94ea1d93c62b60e08e47c543f7ab35d2d` |
| WildFusion s dotrénovaným LightGlue pro rysy | 0.35738 | 58514080 | `8e7ccc6641d8cae1604da793739bf9875213443d9b6508f1000c8d0c3885b666` |
| Lokální shody a potvrzení kresby ještěrů | 0.41899 | 58521685 | `b713c98c4fc775551f7eb54a1ad67080760605e9b8fbf559155fe9ae024c7285` |
| [Graf rysích sousedů a registrace ještěrů přes třetí snímek](../experiments/competition/kaggle_result.json) | 0.43898 | 58527761 | `fd6ffe6378d39b0d48ea92e9c73fb233d3893625cb53df5d348170b354a6123a` |
| [Graf HSU Lab pro ještěry s ověřením skvrn](../experiments/results/07_lizard_hsu_graph/kaggle_result.json) | 0.47044 | 58529085 | `f40110b7774dc27d042f9a9b55e6c0aa242605bf09e2050a25167c9b5482453e` |
| [Upravená pipeline HSU Lab A–F](../experiments/results/08_hsu_full/combined_k80_p512/kaggle_result.json) | 0.60411 | 58532464 | `cdebeb9657e17fd1fa6dcfde28c433877cf4005dc40d56af28944f5229bc88f6` |
| [Sladěné nastavení HSU Lab s delším tréninkem](../experiments/results/09_hsu_aligned/long_k300_p1024/kaggle_result.json) | 0.54651 | 58555711 | `dbaa1d7a9b80b48ba74f1eb3e71c00eee249ed31df07403f2f2845d3b9a8a065` |
| [HSU s kontrolou mločích shluků naučeným embeddingem](../experiments/spot_segmentation/runs/hsu_spot_evidence/competition/kaggle_result.json) | 0.60475 | 58559320 | `41019e7c9d3fac152efc57d2fb66e28539653a2c0c65a194473ee05937498185` |
| [HSU s mločími skvrnami a rysím HardNetem 10×](../experiments/lynx_patch_matching/run/competition/kaggle_result.json) | 0.60684 | 58823156 | `da726f516963f5d15c2cb76f211f57d5d32286116811496153a0bc45297170a7` |
| [HardNet na břišní kresbě ještěrů](../experiments/lizard_patch_matching/run/kaggle_result.json) | 0.60449 | 58823353 | `da6308f6722643ea9d0acd2ff34e546cd5cc7deaecf85b9c281a10c79c14f0b3` |
| [HardNet 6× na želvách](../experiments/salamander_turtle_patches/run/competition_turtle/kaggle_result.json) | 0.60873 | 58823759 | `bc7dd49605f017f8f366672520bd35a377a476f1f291cd532b0ca26ca004b6b7` |
| [Želví HardNet 6× a druhý průchod logistické regrese B](../experiments/pair_mlp/run/SeaTurtleID2022/test/kaggle_result.json) | 0.60106 | 58824661 | `457e5e5d7774f1e582a2a9051c19d995717da0711ff3d10458922e5c6d3ad367` |
| [Druhý průchod želvího HardNetu 6×](../experiments/post40/turtles/competition_hardnet2/kaggle_result.json) | 0.60948 | 58825368 | `98b4dae52abcd6366e6c1ea19eef7151f3978163b54f48f1d63b808ea95c473f` |
| [Rysí MiewID top 12 přes všechny pohledy](../experiments/lynx_pair_verifier/competition/kaggle_result.json) | 0.59733 | 58856843 | `bdc4e3f62d974f0c02f2e97d6ac8e20863d40b609633a6b8c820198b6ff39d37` |
| [Mločí pořadí podle metadat a obrazových shod](../experiments/salamander_order/kaggle_result.json) | 0.76675 | 58881112 | `c8d7293445ee6bbd660d02a5b260e4a651f59625adbe104f3a4b66b1b973ccc5` |
| [GPS a břišní kresba ještěrů](../experiments/lizard_gps/kaggle_result.json) | 0.76448 | 58882161 | `1d948ff9c3a1351a91759436b57e0b5e8144afe817ebc064d0f2107c7ceeda42` |
| [Mločí kresba a pořadí exportu](../experiments/salamander_boundary/kaggle_result.json) | 0.76965 | 58883188 | `e3710b8a00e43cd10797c1539d879e24dcc72e66c1647c6590d713ebf3b6c89f` |
| [Mločí kresba bez pořadí exportu](../experiments/salamander_unordered/kaggle_result.json) | 0.60948 | 58883201 | `15b3e495e52763add6862659060993a384b13e193a248d4396f57907075589b9` |
| [Kalibrovaný graf podobnosti želv](../experiments/59_competition_graph/README.md) | 0.56175 | 59202221 | `6ba02c945ffd820deaf0cf469f1987c9cb9569536620aea39d85039dfaf81488` |
| [LoRA a MiewID přiřazují fotky ke známému jedinci](../experiments/61_lora_consensus/README.md) | 0.60948 | 59514700 | `21ca33e5fb81d3dd461c873c0a98e2ca23aa2c2028c17cddadc08611f5d8d3b8` |
| [Druhové adaptéry LoRA pro MegaDescriptor-L-384](../experiments/60_species_lora/README.md) | 0.60979 | 59514731 | `271915c9ac9fcc1f066df13ebc506b52dfece1b13c58e87cd4ccc262acf0fe2a` |
| [Narovnání kresby mloka před porovnáním](../experiments/63_salamander_pattern/README.md) | 0.61034 | 59704689 | `b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c` |
| [Dvě celé želví sezóny s dosud neviděnými jedinci](../experiments/75_turtle_unseen_seasons/README.md) | 0.61143 | 59720218 | `4109255e8698488e728896a8c8b505450560a53254cd91a6f624ad22fa173737` |
| [Rysí validace se stejnou velikostí a pohledy jako soutěž](../experiments/84_lynx_full_panel/README.md) | 0.61143 | 59720250 | `c56082f80a7a50f6937e2ea7f59cbadf36f1c1558ad13824a44e5567f3d4ddec` |
| [Opakované ověření rozdělení čtyř mločích skupin](../experiments/107_salamander_density_repeats/README.md) | 0.61171 | 59720272 | `2a800c76baf4e615656b223f308ab370d7c144870347758e809cd227d6d7f494` |
| [Přeskupení rysů podle těla na maskovaných fotografiích](../experiments/135_lynx_masked_miew/README.md) | 0.60781 | 59720300 | `3b7cff747eed2e6c76ff5943eeb0c905dcef1cf47988ba7d690dad594a24d904` |
| [Změna skupiny mloků potvrzená dvěma ze tří adaptérů](../experiments/146_salamander_majority/README.md) | 0.61493 | 59740898 | `08a3b60b864e8009232ccff9219971bcd5b11efb6b4aceefa98a5f006ccecdca` |
| [Želvy podle hlav a těla v jednom fotografickém dni](../experiments/172_turtle_stable_head_merges/README.md) | 0.61781 | 59762384 | `9e078eba75b19e1e1d95c405b0ec6d820fe9f276718c7dc46720c27b3cb0cba9` |
