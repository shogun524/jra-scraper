#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
R=202606050411
code=$(curl -sL -A "$UA" -H "X-Requested-With: XMLHttpRequest" -e "https://race.netkeiba.com/odds/index.html?type=b1&race_id=$R" -o probe/y1.json -w "%{http_code}" "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=init"); echo "y1 $code" >> probe/_status.txt
code=$(curl -sL -A "$UA" -H "X-Requested-With: XMLHttpRequest" -o probe/y2.json -w "%{http_code}" "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=init&compress=0&sort=ninki"); echo "y2 $code" >> probe/_status.txt
code=$(curl -sL -A "$UA" -o probe/y3.json -w "%{http_code}" "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=202606050401&type=1&action=init"); echo "y3 $code" >> probe/_status.txt
