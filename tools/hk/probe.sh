#!/bin/bash
# 香港・海外レースのデータが取れるかの確認(GitHubの実行環境から)
mkdir -p probe
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
get(){ n=$1; u=$2; code=$(curl -sL -A "$UA" -o probe/$n -w "%{http_code} %{size_download}" "$u"); echo "$n $code $u" >> probe/_status.txt; }
get hk_res_old.html "https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx?RaceDate=2026/12/07&Racecourse=ST&RaceNo=1"
get hk_res_new.html "https://racing.hkjc.com/en-us/local/information/localresults?racedate=2026/12/07&Racecourse=ST&RaceNo=1"
get hk_card_old.html "https://racing.hkjc.com/racing/information/English/Racing/RaceCard.aspx?RaceDate=2026/12/13&Racecourse=ST&RaceNo=5"
get hk_card_new.html "https://racing.hkjc.com/en-us/local/information/racecard?racedate=2026/12/13&Racecourse=ST&RaceNo=5"
get hk_res_2019.html "https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx?RaceDate=2019/12/08&Racecourse=ST&RaceNo=7"
get hk_horse.html "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx?HorseId=HK_2021_G357"
get hk_fixture.html "https://racing.hkjc.com/racing/information/English/Racing/Fixture.aspx"
get nk_list.html "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20261213"
get nk_ov.html "https://race.netkeiba.com/top/race_list.html?kaisai_date=20261213"
get nk_kaigai.html "https://race.sp.netkeiba.com/?pid=race_list&kaisai_date=20261213"
get jra_hk.pdf "https://jra.jp/news/202612/pdf/121011_01.pdf"
get hk_odds.json "https://bet.hkjc.com/racing/getJSON.aspx?type=winplaodds&date=2026-12-13&venue=ST&start=5&end=5"
ls -la probe
