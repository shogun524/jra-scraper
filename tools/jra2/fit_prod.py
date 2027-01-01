"""本番用: 予測精度モデル(1着)と、締切前の単勝オッズ→確定オッズの予想 を全データで作って data/ に保存。
python tools/jra2/fit_prod.py"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__)); sys.argv = [sys.argv[0], "/tmp/jra2/ds.parquet", "/dev/null"]
import numpy as np, pandas as pd, lightgbm as lgb
src = open(os.path.join(os.path.dirname(__file__), "wf.py"), encoding="utf-8").read().split("d = pd.read_parquet(sys.argv[1])")[0]
exec(src)
d = pd.read_parquet("/tmp/jra2/ds.parquet")
d = d[d.odds_win.notna() & (d.odds_win > 0) & d.finish.notna()]
d = d[d.groupby("race_id").y_win.transform("sum") == 1].sort_values(["race_id", "umaban"]).reset_index(drop=True)
for c in CAT: d[c] = d[c].astype("category")
d["lo"] = np.log(1 / d.odds_win); d["pop_rel"] = d.popularity / d.field_size; d["yr"] = d.race_date.dt.year
tr = d[d.yr >= 2016].copy()
b = fit_beta(tr[tr.yr >= 2024]); tr["p_mkt"] = softmax_by(b * tr.lo.values, tr.race_id.values); tr["p3_mkt"] = harville3(tr.p_mkt.values, tr.race_id.values)
m = lgb.train(P, lgb.Dataset(tr[F + MKT], tr.y_win, categorical_feature=CAT), 150)
m.save_model("data/acc_win.txt")
json.dump(dict(beta=float(b), feats=F + MKT, cat=CAT, ev_min=1.3, odds_max=20.0, trained=f"2016-01〜{d.race_date.max():%Y-%m-%d}"),
          open("data/acc_spec.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("精度モデル 保存 β=%.3f" % b, len(tr))
# 確定オッズの予想(その時点のオッズの水準・レース内の割合・人気の位置・頭数・発走までの分)
om = pd.read_parquet("/home/claude/jra_om/jra_om.parquet"); t = om[om.bet == "単勝"].copy()
t["race_id"] = t.race_id.astype(str); t["umaban"] = t.combo.astype(int)
ds = pd.read_parquet("/tmp/jra2/ds.parquet", columns=["race_id", "umaban", "odds_win", "field_size"]); ds["race_id"] = ds.race_id.astype(str)
t = t.merge(ds, on=["race_id", "umaban"]).dropna(subset=["odds_l", "odds_win"]); t = t[t.odds_l > 0]
def fo_feats(x, oc, mb):
    o = x[oc].astype(float); inv = 1 / o
    return pd.DataFrame({"lo_now": np.log(o), "share": inv / inv.groupby(x.race_id).transform("sum"),
                         "pop_rel": o.groupby(x.race_id).rank() / o.groupby(x.race_id).transform("size"),
                         "field_size": x.field_size.astype(float), "mb": mb})
t = t.reset_index(drop=True)
X = fo_feats(t, "odds_l", t.mb_l.astype(float)); y = np.log(t.odds_win / t.odds_l)
PF = dict(objective="huber", alpha=0.3, learning_rate=0.03, num_leaves=7, min_data_in_leaf=50, verbose=-1)
for a, bb in [("前半", "後半"), ("後半", "前半")]:
    mm = lgb.train(PF, lgb.Dataset(X[t.half == a], y[t.half == a]), 200); g = mm.predict(X[t.half == bb])
    print(f"確定オッズ予想(動きなし版) {a}→{bb}: ずれ そのまま{np.abs(y[t.half==bb]).mean():.3f} → {np.abs(y[t.half==bb]-g).mean():.3f}")
mm = lgb.train(PF, lgb.Dataset(X, y), 200); mm.save_model("data/final_odds.txt")
print("確定オッズ予想 保存", len(t))
