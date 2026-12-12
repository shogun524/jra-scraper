"""
香港の馬のページ(過去の全レース・そのときのレーティングつき)を集める。GitHubの実行環境で動かす。
  python tools/hk/scrape_horses.py ids.txt out/horses_<part>.csv   (ids.txt: HK_2019_D807 のような馬ID 1行1つ)
"""
import csv
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
URL = "https://racing.hkjc.com/racing/information/English/Horse/Horse.aspx"
S = requests.Session(); S.headers["User-Agent"] = UA
COLS = ["race_idx", "pla", "date", "rc_track_course", "dist", "going", "cls", "draw", "rtg", "trainer", "jockey", "lbw", "odds", "wt", "runpos", "time", "hwt", "gear"]


def get(hid, tries=3):
    for i in range(tries):
        try:
            r = S.get(URL, params={"HorseId": hid}, timeout=30)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * i)
    return None


def parse(html, hid):
    soup = BeautifulSoup(html, "html.parser")
    tab = next((t for t in soup.find_all("table") if "Race Index" in t.get_text(" ") and "Rtg." in t.get_text(" ")), None)
    out = []
    if tab is None:
        return out, {}
    for r in tab.find_all("tr")[1:]:
        c = [x.get_text(" ", strip=True) for x in r.find_all("td")]
        if len(c) < 18 or not re.match(r"\d+/\d+/\d+", c[2]):
            continue
        d = dict(zip(COLS, c[:18])); d["hid"] = hid
        dd, mm, yy = d["date"].split("/"); d["date"] = f"{2000 + int(yy) if len(yy) == 2 else yy}-{int(mm):02d}-{int(dd):02d}"
        out.append(d)
    txt = soup.get_text(" ", strip=True)
    prof = {"hid": hid}
    for k, pat in (("origin_age", r"Country of Origin / Age\s*:\s*([^:]+?)\s+(?:Colour|Trainer)"), ("sex", r"Colour / Sex\s*:\s*[^/]+/\s*[^/]+/\s*(\w+)"),
                   ("cur_rtg", r"Current Rating\s*:\s*(\d+)"), ("sire", r"Sire\s*:\s*([^:]+?)\s+Dam"), ("import_type", r"Import Type\s*:\s*([^:]+?)\s+(?:Season|Total)")):
        m = re.search(pat, txt); prof[k] = m.group(1).strip() if m else ""
    return out, prof


NEW = {"T": 2014, "V": 2015, "A": 2016, "B": 2017, "C": 2018, "D": 2019, "E": 2020, "G": 2021, "H": 2022, "J": 2023, "K": 2024, "L": 2025, "M": 2026}
OLD = {"S": 2013, "P": 2012, "N": 2011, "M": 2010, "L": 2009, "K": 2008, "J": 2007, "H": 2006, "G": 2005}


def guess_years(code, first_year):
    """馬番号(例 D807)の頭の文字と、初めて走った年から、馬IDの年(HK_<年>_D807)の候補"""
    c = code[0]
    y = NEW.get(c)
    if y is None or y > first_year + 1:
        y = OLD.get(c, first_year)
    return [y, y - 1, y + 1]


def main():
    ids = []
    for x in open(sys.argv[1]):
        x = x.split()
        if not x:
            continue
        ids.append(x[0] if x[0].startswith("HK_") else (x[0], int(x[1])))
    out = sys.argv[2]
    rows, profs = [], []
    for i, hid in enumerate(ids):
        cands = [hid] if isinstance(hid, str) else [f"HK_{y}_{hid[0]}" for y in guess_years(*hid)]
        for c in cands:
            h = get(c)
            r, p = parse(h, c) if h else ([], {})
            if r:
                rows += r; profs.append(p); break
        if i % 100 == 0:
            print(i, len(ids), len(rows), flush=True)
        time.sleep(0.25)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS + ["hid"]); w.writeheader(); w.writerows(rows)
    with open(out.replace(".csv", "_prof.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hid", "origin_age", "sex", "cur_rtg", "sire", "import_type"]); w.writeheader(); w.writerows(profs)


if __name__ == "__main__":
    main()
