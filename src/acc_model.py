"""予測精度モデル(1/2): 馬の要素 + 単勝オッズで1着率を出す(tools/jra2/wf.py と同じ作り、data/acc_win.txt)。
単勝の「狙い」: 締切前のオッズから確定オッズを予想し(data/final_odds.txt)、
  その予想オッズで出した 1着率 × 予想オッズ(期待値)が 1.3以上、かつ予想オッズが20倍以下の馬。
  検証(確定オッズ、2019-2022で選び): 2023-2024 139点 的中21.6% 回収146% / 2025-2026 91点 的中24.2% 回収141%。
  締切前オッズでの確かめはまだ少ない(2026/11〜12 287レース)ので、1/4から記録して確かめる。
使い方: df = apply(df, "site/acc_feats.csv")  (predict.py が acc_feats.csv を predictions.csv の隣に書く)
付ける列: acc_win(1着率)・acc_odds_pred(確定オッズの予想)・acc_ev・acc_nerai(1=狙い)"""
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
JST = timezone(timedelta(hours=9))
_M = {}


def _load():
    if "m" not in _M:
        import lightgbm as lgb
        try:
            _M["spec"] = json.load(open(os.path.join(DATA, "acc_spec.json"), encoding="utf-8"))
            _M["m"] = lgb.Booster(model_file=os.path.join(DATA, "acc_win.txt"))
            _M["fo"] = lgb.Booster(model_file=os.path.join(DATA, "final_odds.txt"))
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 予測精度モデルを読めません: {e}")
            _M["m"] = None
    return _M.get("m"), _M.get("fo"), _M.get("spec")


def _softmax(s, g):
    s = pd.Series(np.asarray(s, float), index=g.index)
    m = s.groupby(g).transform("max"); e = np.exp(s - m)
    return e / e.groupby(g).transform("sum")


def _harville3(p):
    n = len(p); out = p.copy(); p2 = np.zeros(n); p3 = np.zeros(n)
    for i in range(n):
        r1 = 1 - p[i]
        if r1 <= 1e-9: continue
        for j in range(n):
            if j == i: continue
            pij = p[i] * p[j] / r1; p2[j] += pij; r2 = r1 - p[j]
            if r2 <= 1e-9: continue
            k = np.ones(n, bool); k[[i, j]] = False; p3[k] += pij * p[k] / r2
    return np.clip(out + p2 + p3, 1e-6, 1 - 1e-6)


def _minutes_before(df, now):
    try:
        d = pd.to_datetime(df["race_date"].astype(str).str[:10] + " " + df["post_time"].astype(str), errors="coerce")
        return ((d - pd.Timestamp(now.replace(tzinfo=None))).dt.total_seconds() / 60).values
    except Exception:  # noqa: BLE001
        return np.full(len(df), 10.0)


def apply(df: pd.DataFrame, feats_path: str, now=None) -> pd.DataFrame:
    m, fo, spec = _load()
    for c in ["acc_win", "acc_odds_pred", "acc_ev", "acc_nerai"]:
        df[c] = np.nan
    if m is None or df is None or df.empty or "odds_win" not in df.columns or not os.path.exists(feats_path):
        return df
    X = pd.read_csv(feats_path, low_memory=False)
    X["race_id"] = X["race_id"].astype(str); X["umaban"] = pd.to_numeric(X["umaban"], errors="coerce")
    key = pd.DataFrame({"race_id": df["race_id"].astype(str).values, "umaban": pd.to_numeric(df["umaban"], errors="coerce").values})
    X = key.merge(X.drop_duplicates(["race_id", "umaban"]), on=["race_id", "umaban"], how="left")
    X.index = df.index
    odds = pd.to_numeric(df["odds_win"], errors="coerce")
    rid = df["race_id"].astype(str)
    ok = odds.gt(1.0).groupby(rid).transform("all") & odds.groupby(rid).transform("size").ge(3)
    if not ok.any():
        return df
    now = now or datetime.now(JST)
    mb = _minutes_before(df, now)
    src = df["odds_src"].astype(str) if "odds_src" in df.columns else pd.Series("", index=df.index)
    ok = ok & (src != "yoso")   # 発売前の予想オッズでは出さない
    g = rid[ok]; o = odds[ok]; inv = 1 / o
    F0 = pd.DataFrame({"lo_now": np.log(o), "share": inv / inv.groupby(g).transform("sum"),
                       "pop_rel": o.groupby(g).rank() / o.groupby(g).transform("size"),
                       "field_size": o.groupby(g).transform("size").astype(float), "mb": np.clip(mb[ok.values], 5, 20)})
    lo_pred = np.log(o) + fo.predict(F0[fo.feature_name()])
    past = mb[ok.values] <= 0   # 締切後(確定・確定に近い)は今のオッズのまま
    o_pred = pd.Series(np.where(past, o, np.exp(lo_pred)), index=o.index).round(1).clip(lower=1.0)
    Z = X.loc[ok].copy()
    Z["lo"] = np.log(1 / o_pred)
    Z["p_mkt"] = _softmax(spec["beta"] * Z["lo"], g).values
    Z["pop_rel"] = (o_pred.groupby(g).rank(method="first") / o_pred.groupby(g).transform("size")).values
    Z["p3_mkt"] = np.nan
    for _, ix in Z.groupby(g).groups.items():
        Z.loc[ix, "p3_mkt"] = _harville3(Z.loc[ix, "p_mkt"].values)
    for c in spec["cat"]:
        Z[c] = Z[c].astype("category")
    for c in spec["feats"]:
        if c not in Z.columns:
            Z[c] = np.nan
        if c not in spec["cat"]:
            Z[c] = pd.to_numeric(Z[c], errors="coerce")
    raw = m.predict(Z[spec["feats"]], raw_score=True)
    p = _softmax(raw, g)
    ev = p * o_pred
    df.loc[ok, "acc_win"] = p.round(4).values
    df.loc[ok, "acc_odds_pred"] = o_pred.values
    df.loc[ok, "acc_ev"] = ev.round(2).values
    df.loc[ok, "acc_nerai"] = ((ev >= spec["ev_min"]) & (o_pred <= spec["odds_max"])).astype(int).values
    return df
