"""2つのモデルの確かめ。選ぶ期間 2019-2022 / 確認 前半 2023-2024・後半 2025-2026。
python tools/jra2/evalm.py /tmp/jra2/wf.parquet /tmp/jra/payouts.csv"""
import sys, numpy as np, pandas as pd
d = pd.read_parquet(sys.argv[1]); d["race_id"] = d.race_id.astype(str)
d["um"] = d.umaban.astype(int).astype(str)
pay = pd.read_csv(sys.argv[2], dtype=str); pay["payout"] = pd.to_numeric(pay.payout, errors="coerce")
fuku = pay[pay.bet_type == "複勝"].set_index(["race_id", "combo"]).payout
d["fuku"] = [fuku.get((r, u), 0.0) for r, u in zip(d.race_id, d.um)]
d["fuku"] = d.fuku.fillna(0).where(d.y_top3 == 1, 0)
y = d.race_date.dt.year
d["per"] = np.select([y <= 2022, y <= 2024], ["選ぶ19-22", "前半23-24"], "後半25-26")
PER = ["選ぶ19-22", "前半23-24", "後半25-26"]
print("レース数", d.groupby("per").race_id.nunique().to_dict())

def top(col):
    return d[d.groupby("race_id")[col].rank(ascending=False, method="first") == 1]

print("\n== 予測の当たり方(◎=その並べ方の1位) 1着率 / 3着内率 ==")
d["pop_s"] = -d.popularity
for name, col in [("1番人気", "pop_s"), ("オッズだけ", "p_mkt"), ("精度モデル(1着)", "acc_win"), ("精度モデル(3着内)", "acc_top3"), ("回収率モデル", "roi_win")]:
    t = top(col); g = t.groupby("per")
    print(f"{name:14s}", "  ".join(f"{p}: {g.y_win.mean()[p]*100:5.1f}/{g.y_top3.mean()[p]*100:5.1f}" for p in PER))
print("\n== 勝ち馬に付けた確率の外れ具合(小さいほど良い) ==")
w = d[d.y_win == 1]
for col in ["p_mkt", "acc_win", "roi_win", "roiw_win"]:
    print(f"{col:9s}", "  ".join(f"{p}: {(-np.log(w[w.per==p][col].clip(1e-6))).mean():.4f}" for p in PER))
print("\n== 3着内の確率の外れ具合(1頭ずつの対数損失) ==")
for col in ["p3_mkt", "acc_top3", "roi_top3"]:
    q = d[col].clip(1e-6, 1 - 1e-6); ll = -(d.y_top3 * np.log(q) + (1 - d.y_top3) * np.log(1 - q))
    print(f"{col:9s}", "  ".join(f"{p}: {ll[d.per==p].mean():.4f}" for p in PER))

def res(m, ret):
    s = d[m]; g = s.groupby("per")
    o = []
    for p in PER:
        x = s[s.per == p]
        o.append(f"{p}: {len(x):5d}点 的中{(x[ret]>0).mean()*100:4.1f}% 回収{x[ret].sum()/len(x)/100*100 if len(x) else 0:5.1f}%" if ret=="fuku" else
                 f"{p}: {len(x):5d}点 的中{x.y_win.mean()*100:4.1f}% 回収{(x.y_win*x.odds_win).sum()/max(len(x),1)*100:5.1f}%")
    return "  ".join(o)

print("\n== 単勝 全部買う / 1番人気 ==")
print("全馬    ", res(d.odds_win > 0, "win"))
print("1番人気 ", res(d.popularity == 1, "win"))
print("\n== 単勝: 期待値(確率×オッズ)が一定以上 ==")
rows = []
for col in ["acc_win", "roi_win", "roiw_win"]:
    ev = d[col] * d.odds_win
    for th in [1.0, 1.1, 1.2, 1.3, 1.5, 1.8]:
        for omax in [10, 20, 50, 1000]:
            m = (ev >= th) & (d.odds_win <= omax)
            s = d[m & (d.per == PER[0])]
            if len(s) < 300: continue
            rows.append((col, th, omax, len(s), (s.y_win * s.odds_win).mean() * 100))
R = pd.DataFrame(rows, columns=["model", "th", "omax", "n", "roi"]).sort_values("roi", ascending=False)
print("選ぶ期間の上位:"); print(R.head(8).to_string(index=False))
for col in ["acc_win", "roi_win", "roiw_win"]:
    b = R[R.model == col].iloc[0]
    print(f"{col} 選んだ条件 期待値{b.th}以上・{int(b.omax)}倍以下 ->", res((d[col]*d.odds_win >= b.th) & (d.odds_win <= b.omax), "win"))
print("\n== 複勝: 3着内の確率がオッズの見込みの何倍か ==")
rows = []
for col in ["acc_top3", "roi_top3"]:
    r = d[col] / d.p3_mkt
    for th in [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]:
        for pmin in [0.0, 0.2, 0.35, 0.5]:
            m = (r >= th) & (d[col] >= pmin)
            s = d[m & (d.per == PER[0])]
            if len(s) < 300: continue
            rows.append((col, th, pmin, len(s), s.fuku.mean()))
R = pd.DataFrame(rows, columns=["model", "th", "pmin", "n", "roi"]).sort_values("roi", ascending=False)
print("選ぶ期間の上位:"); print(R.head(8).to_string(index=False))
for col in ["acc_top3", "roi_top3"]:
    b = R[R.model == col].iloc[0]
    print(f"{col} 選んだ条件 {b.th}倍以上・確率{b.pmin}以上 ->", res((d[col]/d.p3_mkt >= b.th) & (d[col] >= b.pmin), "fuku"))
print("複勝 全馬 ", res(d.odds_win > 0, "fuku"))
