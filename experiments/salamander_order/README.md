# 45 – Mločí identita podle pořadí, obrazu a data

Základem je odevzdání 58825368 (veřejné ARI 0,60948). Z 2 409 řádků jsme přepočítali 689 mloků a ověřili shodu všech ostatních 1 720 řádků, schématu a pořadí se vzorem. Varianta používá pořadí exportu soutěžních dat popsané v [auditu 44](../metadata_order_audit/README.md).

Dynamické programování přiřazuje po sobě jdoucí řádky vzestupným číslům identit. Smí číslo přeskočit, změnit identitu mezi sousedy nebo přiřadit souvislý úsek stejnému jedinci. Kandidátní úsek hodnotí podle podobnosti k označeným referencím (MegaDescriptor a dostupný MiewID), společného data a podobnosti navazujících fotek. Pokles číselné přípony názvu uvnitř úseku snižuje skóre. Délkové preference a váhy jsou heuristické. Povolujeme úsek do 24 snímků a identity v rozsahu od 1 po největší označené číslo plus jedna. [Implementace](run.py)

Na simulovaném rozdělení 599 známých snímků 429 jedinců bylo ARI 0,38015 při původním pořadí uvnitř identity a 0,52472 při řazení uvnitř identity podle jména souboru. Simulace se stejným seedem 45 ponechává část identit zcela bez referencí, u ostatních jsou zpravidla dotazem jednotlivé snímky. Tato čísla závisí na simulaci exportu. Na soutěžních fotkách vzniklo 531 skupin proti původním 412. Výsledek souhlasí se všemi 69 silnými obrazovými referencemi z auditu. MiewID vstupuje i do dekodéru, takže jde o kontrolu konzistence. `metrics.json` · `submission_salamander_metadata_order_v2.csv`

Dne 24. 11. 2026 API odmítlo okamžitý upload při vyčerpaném limitu 5/5. Požadovaný komentář je přesně `sallamander metadata exploit`. `queue.log`

Dne 25. 11. Kaggle odmítl první CSV (58856845) kvůli prefixu názvů mločích shluků. Po opravě prefixu při shodném členství všech skupin dosáhlo odevzdání **58881112 veřejného ARI 0,76675**, o **0,15727** více než základ 58825368. API potvrdilo požadovanou poznámku a hash staženého CSV souhlasí s exportem. `kaggle_result_v2.json`
