#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
for y in 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025; do for r in sprint mile cup vase; do get jra${y}_$r.html "https://jra.jp/keiba/overseas/race/${y}hkir/$r/syutsuba.html"; done; done
for y in 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026; do for r in qe2 csp cm; do get jrach${y}_$r.html "https://jra.jp/keiba/overseas/race/${y}hkch/$r/syutsuba.html"; done; done
