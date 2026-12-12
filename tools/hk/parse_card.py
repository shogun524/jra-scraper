"""香港の出走表(RaceCard.aspx)を読む。1頭1行の dict のリストとレースの条件を返す"""
import re

from bs4 import BeautifulSoup

KEYS = {"Horse No.": "no", "Last 6 Runs": "last6", "Horse": "horse", "Brand No.": "code", "Wt.": "wt", "Jockey": "jockey", "Draw": "draw", "Trainer": "trainer",
        "Int'l Rtg.": "intl_rtg", "Rtg.": "rtg", "Rtg.+/-": "rtg_chg", "Horse Wt. (Declaration)": "hwt", "Wt.+/- (vs Declaration)": "hwt_chg", "Best Time": "best",
        "Age": "age", "WFA": "wfa", "Sex": "sex", "Season Stakes": "stakes", "Priority": "priority", "Days since Last Run": "days", "Gear": "gear", "Owner": "owner",
        "Sire": "sire", "Dam": "dam", "Import Cat.": "import_cat"}


def parse_card(html, rno):
    soup = BeautifulSoup(html, "html.parser")
    txt = soup.get_text(" ", strip=True)
    m = re.search(rf"Race {rno} - (.+?) (\w+day), (\w+ \d+, \d{{4}}), (Sha Tin|Happy Valley), (\d\d:\d\d) (Turf|All Weather Track)[^,]*, (\"[^\"]+\" Course, )?(\d+)M, (\w+(?: \w+)?) Prize Money: \$([\d,]+), (?:Rating: (\d+)-(\d+), )?(?:-, )?(Class \d|Group \w+|[\w ]+?) SETUP", txt)
    info = {}
    if m:
        info = {"name": m.group(1), "time": m.group(5), "surface": m.group(6), "course": (m.group(7) or "").strip(", "), "dist": int(m.group(8)), "going": m.group(9),
                "prize": int(m.group(10).replace(",", "")), "rt_hi": m.group(11), "rt_lo": m.group(12), "cls": m.group(13)}
    tab = next((t for t in soup.find_all("table") if "starter" in (t.get("class") or [])), None)
    runs = []
    if tab is None:
        return info, runs
    trs = tab.find_all("tr")
    head = [c.get_text(" ", strip=True) for c in trs[0].find_all(["td", "th"])]
    for r in trs[1:]:
        tds = r.find_all("td")
        c = [x.get_text(" ", strip=True) for x in tds]
        if len(c) != len(head):
            continue
        d = {KEYS.get(h, h): v for h, v in zip(head, c)}
        a = r.find("a", href=re.compile("horseid=", re.I))
        d["hid"] = re.search(r"horseid=([A-Z0-9_]+)", a["href"], re.I).group(1) if a else ""
        runs.append(d)
    return info, runs


if __name__ == "__main__":
    import sys
    i, r = parse_card(open(sys.argv[1], encoding="utf-8").read(), int(sys.argv[2]))
    print(i); [print(x) for x in r[:3]]
