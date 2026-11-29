"""診断: netkeiba の調教(追い切り)ページで、無料で何が読めるか"""
import sys, json, re, requests
from bs4 import BeautifulSoup
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
out = {}
for rid in sys.argv[1:]:
    for nm, url in (("oikiri", f"https://race.netkeiba.com/race/oikiri.html?race_id={rid}"),
                    ("db_training", f"https://db.netkeiba.com/race/{rid}/")):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            r.encoding = r.apparent_encoding
            soup = BeautifulSoup(r.text, "html.parser")
            txt = re.sub(r"\s+", " ", soup.get_text(" "))
            tables = [re.sub(r"\s+", " ", t.get_text(" "))[:600] for t in soup.select("table")][:4]
            out[f"{rid}_{nm}"] = dict(status=r.status_code, len=len(r.text), title=soup.title.get_text() if soup.title else "",
                                      has_time=bool(re.search(r"\d{2}\.\d", txt)), premium="プレミアム" in txt or "会員" in txt,
                                      tables=tables, text=txt[:1500])
        except Exception as e:
            out[f"{rid}_{nm}"] = dict(error=str(e))
json.dump(out, open("/tmp/oikiri_probe.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: {kk: v.get(kk) for kk in ("status", "len", "has_time", "premium", "title")} for k, v in out.items()}, ensure_ascii=False, indent=1))
