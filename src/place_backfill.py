"""12/26: 過去のレースの確定オッズ(単勝・複勝の下限と上限)を取り直して place_hist.csv に保存する(複勝の期待値を確かめるため)。
使い方: python src/place_backfill.py <predictions_*.csv があるフォルダ> <出力csv>"""
import glob, os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from fetch_odds import fetch_win_place_yahoo, fetch_win_place_http

src, out = sys.argv[1], sys.argv[2]
rids = sorted({str(r) for f in glob.glob(os.path.join(src, "predictions_*.csv")) for r in pd.read_csv(f, usecols=["race_id"], dtype=str)["race_id"]})
print(len(rids), "レース", flush=True)
rows = []
for i, rid in enumerate(rids):
    win, place, st = fetch_win_place_yahoo(rid)
    if not place:
        win, place = fetch_win_place_http(rid); st = "netkeiba"
    for u, (lo, hi) in (place or {}).items():
        rows.append(dict(race_id=rid, umaban=int(u), odds_win=(win or {}).get(int(u)), place_lo=lo, place_hi=hi, status=st))
    if i % 50 == 0:
        print(i, rid, st, len(place or {}), flush=True)
    time.sleep(1.0)
pd.DataFrame(rows).to_csv(out, index=False)
print("保存", len(rows), "頭", flush=True)
