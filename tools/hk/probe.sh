#!/bin/bash
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
for R in 2026H1020105 2026H1020107 2026H1020108; do
curl -sL -A "$UA" -o probe/api_$R.json "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=$R&type=1&action=init"
curl -sL -A "$UA" -o probe/sh_$R.html "https://race.netkeiba.com/race/shutuba_abroad.html?race_id=$R"
done
