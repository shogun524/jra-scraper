"""
香港(HKJC)のレース結果を1年分集める。GitHubの実行環境で動かす(この作業環境からは HKJC に届かない)。
  python tools/hk/scrape_results.py 2019 out/
出力: out/runs_<年>.csv(1頭1行)・out/div_<年>.csv(払戻)・out/races_<年>.csv(レースの条件)
日付ごとに LocalResults.aspx?RaceDate=… を開き、「No information」なら開催なし。開催があればレース番号のリンクから全レースを取る。
"""
import csv
import datetime as dt
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
BASE = "https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx"
S = requests.Session(); S.headers["User-Agent"] = UA


def get(params, tries=4):
    for i in range(tries):
        try:
            r = S.get(BASE, params=params, timeout=30)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * i)
    return None


def parse_race(html, date, venue, rno):
    soup = BeautifulSoup(html, "html.parser")
    info = {"date": date, "venue": venue, "rno": rno}
    head = next((t for t in soup.find_all("table") if re.search(rf"RACE {rno}\b", t.get_text(" ", strip=True))), None)
    if head is None:
        return None
    rows = [[c.get_text(" ", strip=True) for c in r.find_all(["td", "th"])] for r in head.find_all("tr")]
    flat = " | ".join(" ; ".join(r) for r in rows)
    m = re.search(r"RACE \d+ \((\d+)\)", flat); info["race_idx"] = m.group(1) if m else ""
    for r in rows:
        if len(r) >= 3 and r[1].startswith("Going"):
            info["cls"] = r[0]; info["going"] = r[2]
        if len(r) >= 3 and r[1].startswith("Course"):
            info["name"] = r[0]; info["course"] = r[2]
        if len(r) >= 2 and r[0].startswith("HK$"):
            info["prize"] = re.sub(r"[^\d]", "", r[0])
    m = re.search(r"(\d{3,4})M", info.get("cls", "")); info["dist"] = m.group(1) if m else ""
    m = re.search(r"\((\d+)-(\d+)\)", info.get("cls", "")); info["rt_hi"], info["rt_lo"] = (m.group(1), m.group(2)) if m else ("", "")
    tab = next((t for t in soup.find_all("table") if "Pla." in t.get_text() and "Win Odds" in t.get_text()), None)
    runs = []
    if tab is not None:
        for r in tab.find_all("tr")[1:]:
            c = [x.get_text(" ", strip=True) for x in r.find_all("td")]
            if len(c) < 12:
                continue
            hm = re.match(r"(.*?)\s*\(([A-Z]\d{3})\)", c[2])
            runs.append({"date": date, "venue": venue, "rno": rno, "pla": c[0], "no": c[1], "horse": hm.group(1) if hm else c[2], "code": hm.group(2) if hm else "",
                         "jockey": c[3], "trainer": c[4], "wt": c[5], "hwt": c[6], "draw": c[7], "lbw": c[8], "runpos": c[9], "time": c[10], "odds": c[11]})
    div = []
    dt_ = next((t for t in soup.find_all("table") if "Dividend" in t.get_text() and "Winning Combination" in t.get_text()), None)
    if dt_ is not None:
        pool = ""
        for r in dt_.find_all("tr"):
            c = [x.get_text(" ", strip=True) for x in r.find_all("td")]
            if len(c) == 3:
                pool, comb, d = c
            elif len(c) == 2 and pool:
                comb, d = c
            else:
                continue
            div.append({"date": date, "venue": venue, "rno": rno, "pool": pool, "comb": comb, "div": d.replace(",", "")})
    return info, runs, div


def main():
    year, out = int(sys.argv[1]), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    d0, d1 = dt.date(year, 1, 1), min(dt.date(year, 12, 31), dt.date.today() - dt.timedelta(days=1))
    R, U, V = [], [], []
    d = d0
    while d <= d1:
        ds = d.strftime("%Y/%m/%d")
        h = get({"RaceDate": ds})
        if h and "No information" not in h and "Pla." in h:
            venue = (re.search(r"Racecourse=(ST|HV)", h) or [None, ""])[1]
            nos = sorted({int(x) for x in re.findall(rf"(?i)racedate={ds}&(?:amp;)?Racecourse={venue}&(?:amp;)?RaceNo=(\d+)", h)} | {1})
            for n in nos:
                hh = h if n == 1 else get({"RaceDate": ds, "Racecourse": venue, "RaceNo": n})
                p = parse_race(hh, d.isoformat(), venue, n) if hh else None
                if p is None and n == 1:
                    hh = get({"RaceDate": ds, "Racecourse": venue, "RaceNo": 1}); p = parse_race(hh, d.isoformat(), venue, 1) if hh else None
                if p:
                    R.append(p[0]); U += p[1]; V += p[2]
                time.sleep(0.3)
            print(ds, venue, len(nos), "races", flush=True)
        d += dt.timedelta(days=1)
        time.sleep(0.2)
    for nm, rows in (("races", R), ("runs", U), ("div", V)):
        if rows:
            keys = sorted({k for r in rows for k in r})
            with open(os.path.join(out, f"{nm}_{year}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(year, len(R), "races", len(U), "runs")


if __name__ == "__main__":
    main()
