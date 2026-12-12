#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -e "https://race.netkeiba.com/" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
R=202606050511
get shutuba.html "https://race.netkeiba.com/race/shutuba.html?race_id=$R"
get api1.json "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=init"
get odds_b1.html "https://race.netkeiba.com/odds/index.html?type=b1&race_id=$R"
get sp_shutuba.html "https://race.sp.netkeiba.com/race/shutuba.html?race_id=$R"
get list13.html "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20261213"
