#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -e "https://race.netkeiba.com/odds/index.html" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
get raceapi.js "https://cdnv2.netkeiba.com/img.race/common/js/raceapi.action.js?2019073001"
R=202606050511
get a1.json "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=init&sort=ninki&compress=0&isPremium=0"
get a2.json "https://race.netkeiba.com/api/api_get_jra_odds.html?pid=api_get_jra_odds&input=UTF-8&output=json&race_id=$R&type=1&action=init&sort=ninki&compress=0"
get a3.json "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=update&sort=ninki&compress=0"
get a4.json "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=b1&action=init"
