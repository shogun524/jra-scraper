"""
香港AI: 結果(results/runs_*.csv・races_*.csv)と馬のページ(horses/horses_*.csv: そのときのレーティング)から
1着率のモデルを作る。オッズを使わない「AIだけ」と、最終オッズと合わせた「オッズ込み」の2つ。
  python tools/hk/hk_model.py <hkdataのフォルダ> <出力フォルダ>
学習 〜2022年 / 早期終了用 2023年 / 確認 2024〜2026年(学習に使っていない)
"""
import glob
import json
import os
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

FEATS = ["rtg", "rtg_rel", "rtg_rk", "wt", "wt_rel", "draw", "draw_rel", "fs", "dist", "aw", "hv", "cls_n", "rt_hi",
         "n_runs", "win_rate", "top3_rate", "last1", "last2", "last3", "avg3", "lbw1", "lbw_avg3", "days", "odds1", "logodds1",
         "rtg_chg", "cls_chg", "dist_chg", "hwt", "hwt_chg", "jk_wr", "jk_n", "tr_wr", "tr_n", "same_dist_wr", "same_dist_n",
         "visitor", "age_run", "jk_rel", "tr_rel", "best_rtg", "rtg_vs_best", "early1", "early_avg3", "rel_odds1",
         "spd1", "spd_best3", "spd_avg3", "spd_rel", "spd_best_rel"]


def lbw_num(s):
    s = str(s or "").strip()
    if s in ("---", "-", ""):
        return 0.0
    w = {"N": .3, "SH": .1, "HD": .2, "NOSE": .05, "SN": .05}
    if s.upper() in w:
        return w[s.upper()]
    m = re.match(r"(\d+)?-?(\d+)/(\d+)$", s)
    if m:
        return float(m.group(1) or 0) + float(m.group(2)) / float(m.group(3))
    try:
        return float(s)
    except ValueError:
        return np.nan


def load(d):
    runs = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(os.path.join(d, "results", "runs_*.csv")))])
    races = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(os.path.join(d, "results", "races_*.csv")))])
    hs = glob.glob(os.path.join(d, "horses", "horses_[0-9].csv"))
    hh = pd.concat([pd.read_csv(f, dtype=str) for f in hs]) if hs else pd.DataFrame(columns=["hid", "date", "rtg"])
    return runs, races, hh


def build(runs, races, hh, card=None):
    """runs: 過去の結果(1頭1行)。card があれば、その行(未来のレース)にも同じ特徴量を付ける"""
    r = runs.copy()
    r["rno"] = r["rno"].astype(int)
    races = races.copy(); races["rno"] = races["rno"].astype(int)
    r = r.merge(races[["date", "venue", "rno", "cls", "dist", "course", "rt_hi", "name"]], on=["date", "venue", "rno"], how="left")
    if card is not None:
        r = pd.concat([r, card], ignore_index=True)
    r["date"] = pd.to_datetime(r["date"])
    for c in ["no", "wt", "hwt", "draw", "odds", "dist", "rt_hi"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r["pla_n"] = pd.to_numeric(r["pla"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    r["fin"] = r["pla_n"]
    r["rid"] = r["date"].dt.strftime("%Y%m%d") + r["venue"] + r["rno"].astype(str).str.zfill(2)
    r["fs"] = r.groupby("rid")["no"].transform("size")
    r["win"] = (r["fin"] == 1).astype(float); r.loc[r["fin"].isna(), "win"] = np.nan
    r["aw"] = r["course"].astype(str).str.contains("ALL WEATHER|All Weather", case=False).astype(int)
    r["hv"] = (r["venue"] == "HV").astype(int)
    cls = r["cls"].astype(str)
    r["cls_n"] = np.select([cls.str.contains("Group One|G1"), cls.str.contains("Group Two|G2"), cls.str.contains("Group Three|G3"), cls.str.contains("Class 1"),
                            cls.str.contains("Class 2"), cls.str.contains("Class 3"), cls.str.contains("Class 4"), cls.str.contains("Class 5"), cls.str.contains("Griffin")],
                           [9, 8, 7, 6, 5, 4, 3, 2, 1], 3)
    r["lbw_n"] = r["lbw"].map(lbw_num)
    rp = r["runpos"].astype(str).str.split()
    r["early"] = pd.to_numeric(rp.str[0], errors="coerce") / r["fs"]
    # そのときのレーティング(馬のページの表から)
    if len(hh):
        h = hh.copy(); h["code"] = h["hid"].str[-4:]; h["date"] = pd.to_datetime(h["date"], errors="coerce"); h["rtg_h"] = pd.to_numeric(h["rtg"], errors="coerce")
        r = r.merge(h[["code", "date", "rtg_h"]].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
    else:
        r["rtg_h"] = np.nan
    if "rtg" in r:
        r["rtg"] = pd.to_numeric(r["rtg"], errors="coerce").fillna(r["rtg_h"])
    else:
        r["rtg"] = r["rtg_h"]
    # 遠征馬: 調教師が香港で30走未満(海外の調教師)
    tn = r.groupby("trainer")["no"].transform("size")
    r["visitor"] = (tn < 30).astype(float)
    # スピード指数: タイムを、同じ場・コース・距離・馬場の(その年までの)平均と比べ、1秒あたり距離で割る(速いほど大きい)
    tm = r["time"].astype(str).str.extract(r"(?:(\d+)[:.])?(\d+)\.(\d+)$")
    r["secs"] = pd.to_numeric(tm[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(tm[1], errors="coerce") + pd.to_numeric(tm[2], errors="coerce") / 100
    if "going" not in r:
        r["going"] = ""
    key = [r["venue"], r["aw"], r["dist"]]
    r["spd_raw"] = r["secs"] / r["dist"] * 1000
    base = r.groupby(["venue", "aw", "dist"])["spd_raw"].transform("median")
    sd = r.groupby(["venue", "aw", "dist"])["spd_raw"].transform("std")
    r["spd"] = -(r["spd_raw"] - base) / sd
    r = r.sort_values(["code", "date"])
    g = r.groupby("code")
    sh = lambda c, k=1: g[c].shift(k)  # noqa: E731
    r["n_runs"] = g.cumcount()
    r["last1"], r["last2"], r["last3"] = sh("fin") / sh("fs"), sh("fin", 2) / sh("fs", 2), sh("fin", 3) / sh("fs", 3)
    r["avg3"] = r[["last1", "last2", "last3"]].mean(axis=1)
    r["lbw1"] = sh("lbw_n"); r["lbw_avg3"] = pd.concat([sh("lbw_n", k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    r["early1"] = sh("early"); r["early_avg3"] = pd.concat([sh("early", k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    r["days"] = (r["date"] - sh("date")).dt.days
    r["odds1"] = sh("odds"); r["logodds1"] = np.log(r["odds1"])
    cw = g["win"].cumsum() - r["win"].fillna(0); r["win_rate"] = cw / r["n_runs"].replace(0, np.nan)
    r["t3"] = (r["fin"] <= 3).astype(float); ct = g["t3"].cumsum() - r["t3"].fillna(0); r["top3_rate"] = ct / r["n_runs"].replace(0, np.nan)
    r["rtg_chg"] = r["rtg"] - sh("rtg"); r["cls_chg"] = r["cls_n"] - sh("cls_n"); r["dist_chg"] = r["dist"] - sh("dist")
    r["hwt_chg"] = r["hwt"] - sh("hwt")
    r["best_rtg"] = g["rtg"].cummax(); r["rtg_vs_best"] = r["rtg"] - r["best_rtg"]
    r["age_run"] = r["n_runs"]
    r["spd1"] = sh("spd"); sp3 = pd.concat([sh("spd", k) for k in (1, 2, 3)], axis=1)
    r["spd_best3"] = sp3.max(axis=1); r["spd_avg3"] = sp3.mean(axis=1)
    # 同じくらいの距離での勝率
    r["db"] = pd.cut(r["dist"], [0, 1100, 1300, 1500, 1700, 1900, 2100, 9999], labels=False)
    gd = r.groupby(["code", "db"])
    r["same_dist_n"] = gd.cumcount(); r["same_dist_wr"] = (gd["win"].cumsum() - r["win"].fillna(0)) / r["same_dist_n"].replace(0, np.nan)
    # 騎手・調教師の直近365日の勝率(その日より前)
    for who, pre in (("jockey", "jk"), ("trainer", "tr")):
        d = r[["date", who, "win"]].copy(); d["one"] = 1
        daily = d.groupby([who, "date"]).agg(w=("win", "sum"), n=("one", "sum")).reset_index().sort_values([who, "date"])
        out = []
        for k, x in daily.groupby(who):
            x = x.set_index("date")
            rw = x["w"].rolling("365D", closed="left").sum(); rn = x["n"].rolling("365D", closed="left").sum()
            out.append(pd.DataFrame({who: k, "date": x.index, pre + "_w": rw.values, pre + "_n": rn.values}))
        o = pd.concat(out)
        r = r.merge(o, on=[who, "date"], how="left")
        r[pre + "_wr"] = (r[pre + "_w"] + 1) / (r[pre + "_n"] + 12)
    # レースの中での比べ
    gr = r.groupby("rid")
    r["rtg_rel"] = r["rtg"] - gr["rtg"].transform("mean"); r["rtg_rk"] = gr["rtg"].rank(ascending=False)
    r["wt_rel"] = r["wt"] - gr["wt"].transform("mean"); r["draw_rel"] = r["draw"] / r["fs"]
    r["jk_rel"] = r["jk_wr"] - gr["jk_wr"].transform("mean"); r["tr_rel"] = r["tr_wr"] - gr["tr_wr"].transform("mean")
    r["rel_odds1"] = r["logodds1"] - gr["logodds1"].transform("mean")
    r["spd_rel"] = r["spd_avg3"] - gr["spd_avg3"].transform("mean"); r["spd_best_rel"] = r["spd_best3"] - gr["spd_best3"].transform("mean")
    return r


def softmax_by(s, gid):
    s = pd.Series(s); e = np.exp(s - s.groupby(gid.values).transform("max").values)
    return (e / e.groupby(gid.values).transform("sum").values).values


def train(r):
    r = r[r["win"].notna() & r["odds"].gt(0)].copy()
    y = r["date"].dt.year
    tr, va, te = r[y <= 2022], r[y == 2023], r[y >= 2024]
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1)
    m = lgb.train(prm, lgb.Dataset(tr[FEATS], tr["win"]), 3000, valid_sets=[lgb.Dataset(va[FEATS], va["win"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    r["ai_raw"] = m.predict(r[FEATS], num_iteration=m.best_iteration)
    r["ai"] = softmax_by(np.log(r["ai_raw"].clip(1e-6)), r["rid"])
    r["mkt"] = softmax_by(-np.log(r["odds"]), r["rid"])
    # オッズ込み: log p = a·log(市場) + b·log(AI)(2023年で決める)
    from scipy.optimize import minimize
    v = r[y == 2023]
    def nll(w, d):
        p = softmax_by(w[0] * np.log(d["mkt"]) + w[1] * np.log(d["ai"]), d["rid"])
        return -np.log(np.clip(p[d["win"].values == 1], 1e-9, 1)).mean()
    w = minimize(lambda w: nll(w, v), [1.0, 0.1], method="Nelder-Mead").x
    r["mm"] = softmax_by(w[0] * np.log(r["mkt"]) + w[1] * np.log(r["ai"]), r["rid"])
    rep = {}
    for nm, d in (("2024〜2026(確認)", r[y >= 2024]), ("2023(決め)", r[y == 2023])):
        rr = {}
        for k in ("ai", "mkt", "mm"):
            p = d[k].values; win = d["win"].values == 1
            rr[k] = dict(logloss=round(float(-np.log(np.clip(p[win], 1e-9, 1)).mean()), 4))
            top = d.loc[d.groupby("rid")[k].idxmax()]
            rr[k]["top_win"] = round(float(top["win"].mean()), 4)
            rr[k]["top_roi"] = round(float((top["win"] * top["odds"]).mean()), 4)
        rr["races"] = int(d["rid"].nunique()); rep[nm] = rr
    imp = sorted(zip(FEATS, m.feature_importance("gain")), key=lambda z: -z[1])
    return m, w, rep, imp, r


if __name__ == "__main__":
    d, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    runs, races, hh = load(d)
    r = build(runs, races, hh)
    m, w, rep, imp, r = train(r)
    m.save_model(os.path.join(out, "hk_win.txt"), num_iteration=m.best_iteration)
    json.dump({"w": list(map(float, w)), "report": rep, "imp": [[a, float(b)] for a, b in imp[:25]], "feats": FEATS}, open(os.path.join(out, "hk_model.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1)); print("w", w); print(imp[:15])
