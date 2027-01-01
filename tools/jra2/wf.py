"""JRA 予測精度モデルと回収率モデルの先行き検証(年ごとに、その年より前だけで学習して予想)。
  精度モデル : 馬の要素 + オッズ(市場の見込み)をすべて使い、当たる確率をできるだけ正確に出す。◎・印用。
  回収率モデル: 市場の見込み(オッズから作った確率)を出発点に固定し、馬の要素だけで「市場がずれている分」を学ぶ。
               オッズそのものは要素に入れない(ずれを学ばせるため)。期待値の高い馬を選ぶ用。
  roiw       : 回収率モデルの別案。勝った馬の重みをオッズに比例させて学習(穴が当たる形を重く見る)。
python tools/jra2/wf.py /tmp/jra2/ds.parquet /tmp/jra2/wf.parquet
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import numpy as np, pandas as pd, lightgbm as lgb
import past_features
from walkforward_preds import NUM, CAT

F = NUM + CAT + past_features.FEATURES
MKT = ["lo", "p_mkt", "pop_rel", "p3_mkt"]
P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=42, num_threads=2)


def softmax_by(s, gid):
    s = pd.Series(s); m = s.groupby(gid).transform("max"); e = np.exp(s - m)
    return (e / e.groupby(gid).transform("sum")).values


def fit_beta(d):
    from scipy.optimize import minimize_scalar
    lo = d.lo.values; g = d.race_id.values; y = d.y_win.values
    def f(b):
        p = softmax_by(b * lo, g); return -np.log(np.clip(p[y == 1], 1e-9, 1)).mean()
    return minimize_scalar(f, bounds=(0.5, 1.6), method="bounded").x


def harville3(p, gid):
    out = np.zeros(len(p)); s = pd.Series(np.arange(len(p))).groupby(gid)
    for _, ix in s:
        ix = ix.values; q = p[ix]; n = len(q)
        p2 = np.zeros(n); p3 = np.zeros(n)
        for i in range(n):
            r1 = 1 - q[i]
            if r1 <= 1e-9: continue
            for j in range(n):
                if j == i: continue
                pij = q[i] * q[j] / r1; p2[j] += pij
                r2 = r1 - q[j]
                if r2 <= 1e-9: continue
                k = np.ones(n, bool); k[[i, j]] = False
                p3[k] += pij * q[k] / r2
        out[ix] = q + p2 + p3
    return np.clip(out, 1e-6, 1 - 1e-6)


def logit(x): x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


d = pd.read_parquet(sys.argv[1])
d = d[d.odds_win.notna() & (d.odds_win > 0) & d.finish.notna()]
ok = d.groupby("race_id").y_win.transform("sum") == 1
d = d[ok].sort_values(["race_id", "umaban"]).reset_index(drop=True)
for c in CAT: d[c] = d[c].astype("category")
d["lo"] = np.log(1 / d.odds_win)
d["pop_rel"] = d.popularity / d.field_size
d["yr"] = d.race_date.dt.year
print("rows", len(d), flush=True)
out = []
for Y in range(int(os.environ.get("Y0", 2019)), 2027):
    tr = d[(d.yr >= Y - 11) & (d.yr < Y)].copy(); te = d[d.yr == Y].copy()
    b = fit_beta(tr[tr.yr >= Y - 3])
    for x in (tr, te):
        x["p_mkt"] = softmax_by(b * x.lo.values, x.race_id.values)
    tr["p3_mkt"] = harville3(tr.p_mkt.values, tr.race_id.values); te["p3_mkt"] = harville3(te.p_mkt.values, te.race_id.values)
    va = tr.yr == Y - 1  # 木の本数を決める用(学習の最後の1年)
    def run(name, tgt, feats, init=None, w=None):
        kw = dict(categorical_feature=[c for c in CAT if c in feats])
        it, iv = (init[~va.values], init[va.values]) if init is not None else (None, None)
        wt = w[~va.values] if w is not None else None
        dt = lgb.Dataset(tr.loc[~va, feats], tr.loc[~va, tgt], init_score=it, weight=wt, **kw)
        dv = lgb.Dataset(tr.loc[va, feats], tr.loc[va, tgt], init_score=iv, reference=dt, **kw)
        m = lgb.train(P, dt, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(80, verbose=False)])
        nb = m.best_iteration or 100
        dall = lgb.Dataset(tr[feats], tr[tgt], init_score=init, weight=w, **kw)
        m = lgb.train(P, dall, int(nb * 1.1))
        raw = m.predict(te[feats], raw_score=True)
        print(f"  {Y} {name} 木{nb}", flush=True)
        return raw
    te["acc_win"] = softmax_by(run("精度1着", "y_win", F + MKT), te.race_id.values)
    r = run("精度3着内", "y_top3", F + MKT); te["acc_top3"] = 1 / (1 + np.exp(-r))
    r = run("回収1着", "y_win", F, init=logit(tr.p_mkt.values)) + logit(te.p_mkt.values); te["roi_win"] = softmax_by(r, te.race_id.values)
    r = run("回収3着内", "y_top3", F, init=logit(tr.p3_mkt.values)) + logit(te.p3_mkt.values); te["roi_top3"] = 1 / (1 + np.exp(-r))
    w = np.where(tr.y_win.values == 1, np.clip(tr.odds_win.values, 1, 100) ** 0.5, 1.0)
    r = run("回収1着(穴重み)", "y_win", F, init=logit(tr.p_mkt.values), w=w) + logit(te.p_mkt.values); te["roiw_win"] = softmax_by(r, te.race_id.values)
    out.append(te[["race_id", "race_date", "umaban", "finish", "y_win", "y_top3", "odds_win", "popularity", "field_size",
                   "race_class", "surface", "track_code", "distance", "p_mkt", "p3_mkt", "acc_win", "acc_top3", "roi_win", "roi_top3", "roiw_win"]])
    pd.concat(out).to_parquet(sys.argv[2])
    print(Y, "done", te.race_id.nunique(), "races β=%.3f" % b, flush=True)
