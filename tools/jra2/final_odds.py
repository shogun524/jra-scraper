"""締切前(約30分前・約10分前)の単勝オッズから確定オッズを予想する。2026/11/14〜12/27(gh-pages の odds_history)。
前半(11/14〜12/6)で作って後半(12/12〜12/27)で確かめる・その逆。"""
import numpy as np, pandas as pd, lightgbm as lgb
om = pd.read_parquet("/home/claude/jra_om/jra_om.parquet"); t = om[om.bet == "単勝"].copy()
t["race_id"] = t.race_id.astype(str); t["umaban"] = t.combo.astype(int)
ds = pd.read_parquet("/tmp/jra2/ds.parquet", columns=["race_id", "umaban", "odds_win", "field_size", "race_class", "y_win"])
ds["race_id"] = ds.race_id.astype(str)
t = t.merge(ds, on=["race_id", "umaban"], how="inner").dropna(subset=["odds_l", "odds_e", "odds_win"])
t = t[(t.odds_l > 0) & (t.odds_e > 0)]
t["y"] = np.log(t.odds_win / t.odds_l)
t["lo_l"] = np.log(t.odds_l); t["mv"] = np.log(t.odds_l / t.odds_e); t["mb"] = t.mb_l
inv = 1 / t.odds_l; t["share"] = inv / inv.groupby(t.race_id).transform("sum")
t["pop_rel"] = t.groupby("race_id").odds_l.rank() / t.groupby("race_id").odds_l.transform("size")
F = ["lo_l", "mv", "mb", "share", "pop_rel", "field_size"]
print("馬", len(t), "レース", t.race_id.nunique(), t.half.value_counts().to_dict())
P = dict(objective="huber", alpha=0.3, learning_rate=0.03, num_leaves=7, min_data_in_leaf=50, verbose=-1)
for a, b in [("前半", "後半"), ("後半", "前半")]:
    tr, te = t[t.half == a], t[t.half == b].copy()
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y), 200)
    # 線形: y = c0 + c1*mv + c2*lo_l
    X = np.c_[np.ones(len(tr)), tr.mv, tr.lo_l, tr.mb]; c = np.linalg.lstsq(X, tr.y, rcond=None)[0]
    te["g"] = m.predict(te[F]); te["l"] = np.c_[np.ones(len(te)), te.mv, te.lo_l, te.mb] @ c
    e0 = np.abs(te.y).mean(); e1 = np.abs(te.y - te.g).mean(); e2 = np.abs(te.y - te.l).mean()
    w0 = (np.abs(te.y) > np.log(1.2)).mean()
    print(f"{a}で作り{b}で確認: 確定オッズとのずれ(平均、対数) そのまま{e0:.3f} 木{e1:.3f} 線形{e2:.3f}  2割以上ずれる馬 {w0*100:.0f}%→木{(np.abs(te.y-te.g)>np.log(1.2)).mean()*100:.0f}%")
    # 10分前から下がる/上がる方向を当てられたか
    s = te[np.abs(te.y) > np.log(1.1)]
    print(f"   1割以上動いた馬のうち、動く向きを当てた割合 木{(np.sign(s.g)==np.sign(s.y)).mean()*100:.0f}%  (10分前→確定で 下がる馬 {(te.y<0).mean()*100:.0f}%)")
    print("   線形の係数 定数%.3f 30→10分の動き%.3f オッズ水準%.3f 残り分%.4f" % tuple(c))

# 交差で予想した確定オッズを保存(前半の馬は後半で作った木、後半の馬は前半で作った木)
t["pred"] = np.nan
for a, b in [("前半", "後半"), ("後半", "前半")]:
    m = lgb.train(P, lgb.Dataset(t[t.half == a][F], t[t.half == a].y), 200)
    t.loc[t.half == b, "pred"] = t.loc[t.half == b, "odds_l"] * np.exp(m.predict(t.loc[t.half == b, F]))
t[["race_id", "umaban", "odds_l", "pred", "half"]].to_parquet("/tmp/jra2/pred_final.parquet")
