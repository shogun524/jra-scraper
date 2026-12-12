#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
get horse_no.html "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx?HorseNo=G357"
get horse_old.html "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx?HorseId=HK_2016_A123"
for n in 1 2 3 4 5 6 7 8 9 10 11; do get card_$n.html "https://racing.hkjc.com/racing/information/English/Racing/RaceCard.aspx?RaceDate=2026/12/13&Racecourse=ST&RaceNo=$n"; done
