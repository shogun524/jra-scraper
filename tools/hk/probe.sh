#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
for r in sprint mile cup; do get jra26_$r.html "https://jra.jp/keiba/overseas/race/2026hkir/$r/syutsuba.html"; done
get jra25_sprint.html "https://jra.jp/keiba/overseas/race/2025hkir/sprint/syutsuba.html"
get jra_ov_top.html "https://jra.jp/keiba/overseas/"
get jra_ov_sched.html "https://jra.jp/keiba/overseas/schedule/"
