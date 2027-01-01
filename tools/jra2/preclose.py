"""精度モデル(2025年までで学習)を、2026/11/14〜12/20 の発走10分前の単勝オッズで当てはめ直して、確定オッズのときと比べる"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__)); sys.argv = [sys.argv[0], "/tmp/jra2/ds.parquet", "/dev/null"]
import importlib.util, numpy as np, pandas as pd, lightgbm as lgb
src = open(os.path.join(os.path.dirname(__file__), "wf.py"), encoding="utf-8").read().split("d = pd.read_parquet(sys.argv[1])")[0]
exec(src)
d = pd.read_parquet("/tmp/jra2/ds.parquet")
d = d[d.odds_win.notna() & (d.odds_win > 0) & d.finish.notna()]
d = d[d.groupby("race_id").y_win.transform("sum") == 1].sort_values(["race_id", "umaban"]).reset_index(drop=True)
for c in CAT: d[c] = d[c].astype("category")
d["lo"] = np.log(1 / d.odds_win); d["pop_rel"] = d.popularity / d.field_size; d["yr"] = d.race_date.dt.year
tr = d[(d.yr >= 2015) & (d.yr <= 2025)].copy()
b = fit_beta(tr[tr.yr >= 2023]); tr["p_mkt"] = softmax_by(b * tr.lo.values, tr.race_id.values); tr["p3_mkt"] = harville3(tr.p_mkt.values, tr.race_id.values)
m = lgb.train(P, lgb.Dataset(tr[F + MKT], tr.y_win, categorical_feature=CAT), 140)
om = pd.read_parquet("/home/claude/jra_om/jra_om.parquet"); om = om[om.bet == "単勝"]
om = om.assign(race_id=om.race_id.astype(str), umaban=om.combo.astype(int))[["race_id", "umaban", "odds_l"]]
te = d[d.race_date >= "2026-11-14"].copy(); te["race_id"] = te.race_id.astype(str)
te = te.merge(om, on=["race_id", "umaban"], how="left").merge(pd.read_parquet("/tmp/jra2/pred_final.parquet")[["race_id", "umaban", "pred"]], on=["race_id", "umaban"], how="left")
full = te.groupby("race_id").odds_l.transform(lambda s: s.notna().all()) & te.groupby("race_id").pred.transform(lambda s: s.notna().all())
te = te[full].copy()
out = {}
for k, oc in [("確定", "odds_win"), ("10分前", "odds_l"), ("予想確定", "pred")]:
    x = te.copy(); x["lo"] = np.log(1 / x[oc]); x["popularity"] = x.groupby("race_id")[oc].rank(method="first"); x["pop_rel"] = x.popularity / x.field_size
    x["p_mkt"] = softmax_by(b * x.lo.values, x.race_id.values); x["p3_mkt"] = harville3(x.p_mkt.values, x.race_id.values)
    x["p"] = softmax_by(m.predict(x[F + MKT], raw_score=True), x.race_id.values); x["ev"] = x.p * x[oc]
    out[k] = x
print("レース", te.race_id.nunique())
for th, om_ in [(1.3, 20), (1.2, 20), (1.1, 20), (1.0, 20), (0.9, 20)]:
    for k in out:
        x = out[k]; s = x[(x.ev >= th) & (x[{"確定": "odds_win", "10分前": "odds_l", "予想確定": "pred"}[k]] <= om_)]
        print(f"期待値{th}以上 {k:4s}: {len(s):3d}点 的中{s.y_win.mean()*100:4.1f}% 回収(確定オッズで払戻){(s.y_win*s.odds_win).mean()*100:5.1f}%")
a = set(map(tuple, out["確定"].query("ev>=1.1 and odds_win<=20")[["race_id", "umaban"]].values)); c = set(map(tuple, out["10分前"].query("ev>=1.1 and odds_l<=20")[["race_id", "umaban"]].values))
print("期待値1.1以上で選ばれた馬の重なり", len(a & c), "/ 確定", len(a), "/ 10分前", len(c))
p_ = set(map(tuple, out["予想確定"].query("ev>=1.1 and pred<=20")[["race_id", "umaban"]].values))
print("予想確定オッズで選んだ馬と確定オッズで選んだ馬の重なり", len(a & p_), "/", len(p_))
