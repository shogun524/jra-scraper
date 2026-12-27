"""12/27: JRAが公表している「クッション値・含水率一覧」(開催ごとのPDF)を集めて data/cushion.csv にする。

PDF: https://www.jra.go.jp/keiba/baba/archive/{年}pdf/{競馬場}{回:02}.pdf
1行の例: 第10日 10月31日 土曜日 B 07:00 9.2 06:00 10.8 9.5 12.6 14.7
  → 開催日次, 月日, 曜日, 使用コース, クッション値の測定時刻, クッション値, 含水率の測定時刻,
    芝(ゴール前), 芝(4コーナー), ダート(ゴール前), ダート(4コーナー)
金曜の測定(開催前日)の行もある。レースの日の値を使う。

使い方: python src/cushion.py 2020 2026 --out data/cushion.csv   (全部)
        python src/cushion.py --current --out data/cushion.csv     (今年の分だけ取り直して足す)
"""
import argparse, io, os, re, sys, time
import pandas as pd
import requests

VENUES = {"sapporo": "01", "hakodate": "02", "fukushima": "03", "niigata": "04", "tokyo": "05",
          "nakayama": "06", "chukyo": "07", "kyoto": "08", "hanshin": "09", "kokura": "10"}
URL = "https://www.jra.go.jp/keiba/baba/archive/{y}pdf/{v}{k:02d}.pdf"
NUM = r"(\d{1,2}\.\d|－|-|―)"
ROW = re.compile(r"第\s*(\d+)\s*日\s+(\d{1,2})月\s*(\d{1,2})日\s+(\S)曜日\s+([A-DＡ-Ｄ]?)\s*(\d{1,2}:\d{2})?\s*" + NUM + r"?\s*(\d{1,2}:\d{2})?\s*"
                 + NUM + r"?\s*" + NUM + r"?\s*" + NUM + r"?\s*" + NUM + r"?")


def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def parse_pdf(data, year, venue):
    import pdfplumber
    rows = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    for line in text.splitlines():
        m = ROW.search(line.replace("\u3000", " "))
        if not m: continue
        g = m.groups()
        rows.append(dict(date=f"{year}-{int(g[1]):02d}-{int(g[2]):02d}", track_code=VENUES[venue], day_no=int(g[0]), wday=g[3],
                         course=g[4] or None, cushion=_f(g[6]), wt_goal=_f(g[8]), wt_4c=_f(g[9]), wd_goal=_f(g[10]), wd_4c=_f(g[11])))
    return rows


def fetch(years, sess, sleep=1.0):
    out = []
    for y in years:
        for v in VENUES:
            for k in range(1, 7):
                url = URL.format(y=y, v=v, k=k)
                try:
                    r = sess.get(url, timeout=30)
                except Exception as e:  # noqa: BLE001
                    print("NG", url, e); time.sleep(sleep); continue
                time.sleep(sleep)
                if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                    if r.status_code not in (404,): print("skip", r.status_code, url, r.content[:60])
                    continue
                rows = parse_pdf(r.content, y, v)
                print("OK", url, len(rows)); out += rows
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("y0", nargs="?", type=int); ap.add_argument("y1", nargs="?", type=int)
    ap.add_argument("--current", action="store_true"); ap.add_argument("--out", default="data/cushion.csv")
    a = ap.parse_args()
    s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0 (personal research; keiba-ai)"
    if a.current:
        import datetime as dt
        years = [dt.date.today().year]
    else:
        years = list(range(a.y0, a.y1 + 1))
    df = fetch(years, s)
    if os.path.exists(a.out):
        old = pd.read_csv(a.out, dtype={"track_code": str})
        df = pd.concat([old, df]) if len(df) else old
    if not len(df): sys.exit("1件も取れませんでした")
    df = df.drop_duplicates(["date", "track_code"], keep="last").sort_values(["date", "track_code"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False); print("rows", len(df), "dates", df.date.min() if len(df) else None, df.date.max() if len(df) else None)
