# Fotografický atlas

Po připojení dat do /data/animal-clef-26-zcu-fav spusťte z kořene projektu příkaz `python dataset_browser/server.py`. Atlas se otevře na adrese [127.0.0.1, port 8080](http://127.0.0.1:8080). V Dockeru použijte parametr `--bind 0.0.0.0` a port publikujte pouze na localhostu hostitele.

Atlas čte metadata a původní snímky přímo z datasetu. Podle dostupných výsledků navíc zobrazí výřezy, masky, skvrny a odhady skupin z experimentu 49. Záložky se ukládají do prohlížeče.
