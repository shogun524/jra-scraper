#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
R=202606050511
i=0
for q in "type=1&action=init&compress=1" "type=1&action=init&sort=ninki&compress=1&isPremium=0" "type=yoso&action=init" "type=1&action=yoso" "type=1&action=init&yoso=1" "type=0&action=init"; do
  i=$((i+1)); code=$(curl -sL -A "$UA" -H "X-Requested-With: XMLHttpRequest" -e "https://race.netkeiba.com/odds/index.html?type=b1&race_id=$R" -o probe/q$i.json -w "%{http_code}" "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&$q"); echo "q$i $code $q" >> probe/_status.txt
done
curl -sL -A "$UA" -o probe/yjn.js "https://cdnv2.netkeiba.com/img.yoso/common/js/yoso/YosoJraNar.js?20251003"
curl -sL -A "$UA" -o probe/odds_b1_sp.html "https://race.sp.netkeiba.com/?pid=odds_view&type=b1&race_id=$R"
