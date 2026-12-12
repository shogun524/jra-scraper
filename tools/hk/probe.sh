#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -e "https://race.netkeiba.com/" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
get odds_yoso.js "https://cdnv2.netkeiba.com/img.race/common/js/race/odds_yoso.js?2019073001"
get shutuba_js.txt "https://race.netkeiba.com/race/shutuba.html?race_id=202606050511"
