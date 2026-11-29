"""
調教(追い切り)の評価を netkeiba から集める(無料で読める「評価(A〜D)」と「短評」)。
  python src/oikiri.py --races races.txt --part 0 --parts 4 --out oikiri_0.csv [--have oikiri.csv]
  python src/oikiri.py test --race 202605050801
出力: race_id, umaban, horse, grade(A/B/C/D), comment
"""
import argparse
import csv
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
URL = "https://race.netkeiba.com/race/oikiri.html?race_id={}"
S = requests.Session()
S.headers["User-Agent"] = UA


def parse(html, rid):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for tr in soup.select("table tr"):
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue
        txt = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tds]
        um = next((t for t in txt[1:3] if t.isdigit()), None)
        grade = next((t for t in reversed(txt) if t in ("A", "B", "C", "D", "E")), "")
        name_td = tr.select_one(".Horse_Name, td.Horse_Info a, .HorseName")
        horse = name_td.get_text(strip=True) if name_td else ""
        cm = tr.select_one(".Training_Critic, td.Critic")
        comment = cm.get_text(" ", strip=True) if cm else ""
        if not comment:
            for t in txt:
                if t and not t.isdigit() and t not in ("A", "B", "C", "D", "E") and "◎" not in t and t != horse and len(t) <= 8 and "前走" not in t:
                    comment = t
        if um and grade:
            out.append(dict(race_id=rid, umaban=int(um), horse=horse, grade=grade, comment=comment))
    return out


def fetch(rid):
    for i in range(3):
        try:
            r = S.get(URL.format(rid), timeout=30)
            r.encoding = r.apparent_encoding
            if r.status_code == 200:
                return parse(r.text, rid)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] {rid}: {e}", file=sys.stderr)
        time.sleep(2 + i * 3)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--race")
    ap.add_argument("--races")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default="oikiri.csv")
    ap.add_argument("--have")
    ap.add_argument("--max-minutes", type=float, default=330)
    a = ap.parse_args()
    if a.cmd == "test":
        for r in fetch(a.race):
            print(r)
        return
    rids = [x.strip() for x in open(a.races) if x.strip()]
    rids = [r for i, r in enumerate(sorted(set(rids))) if i % a.parts == a.part]
    have = set()
    for f in [a.have, a.out]:
        if f and os.path.exists(f):
            have |= {row["race_id"] for row in csv.DictReader(open(f, encoding="utf-8"))}
    todo = [r for r in rids if r not in have]
    print(f"対象 {len(rids)} / 取得済み {len(rids) - len(todo)} / 残り {len(todo)}", flush=True)
    new = not os.path.exists(a.out)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["race_id", "umaban", "horse", "grade", "comment"])
        if new:
            w.writeheader()
        for i, rid in enumerate(todo):
            rows = fetch(rid)
            for r in rows:
                w.writerow(r)
            if not rows:
                w.writerow(dict(race_id=rid, umaban=0, horse="", grade="", comment=""))
            f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} {rid} {len(rows)}頭", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                print("時間切れ。続きは次回")
                break
            time.sleep(0.7)


if __name__ == "__main__":
    main()
