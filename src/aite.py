"""
JRA の AI相手選び・おまかせ(12/5)。競輪の aite.py(keirin-scraper)のページをそのまま使う。
  write(pred_csv, site)  … site/aite_data.json(全レースの3連単の出目確率とオッズ)と site/aite.html を書く
出目確率: 込%(オッズ込みの1着率・無ければAIの1着率)からハービルの式で3連単の各目の確率を出す。
オッズ: odds_snapshot.py が発走60分前から取る3連単(type=8)の最新値(odds_history/tan_latest_<日付>.json)。
"""
import datetime
import itertools
import json
import os
import sys
from zoneinfo import ZoneInfo

import pandas as pd

JST = ZoneInfo("Asia/Tokyo")
HERE = os.path.dirname(os.path.abspath(__file__))
WAKU_COLORS = {1: ("#FFFFFF", "#2A2118"), 2: ("#1A1A1A", "#FFFFFF"), 3: ("#D0342C", "#FFFFFF"), 4: ("#1E5FA8", "#FFFFFF"),
               5: ("#EFC94C", "#2A2118"), 6: ("#2E8B57", "#FFFFFF"), 7: ("#E8792B", "#FFFFFF"), 8: ("#E8A0BC", "#2A2118")}
TRACK_NAMES = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def _v(x, nd=1):
    try:
        f = float(x)
        return None if f != f else round(f, nd)
    except (TypeError, ValueError):
        return None


def _ent(r):
    """新しいページの出走表用: 1頭分"""
    sx = {"牡": "牡", "牝": "牝", "セ": "セ"}.get(str(r.get("sex") or ""), str(r.get("sex") or ""))
    return dict(c=int(r["umaban"]), w=_v(r.get("waku"), 0), sa=f'{sx}{int(r["age"]) if _v(r.get("age")) else ""}', kg=_v(r.get("weight_carry")),
                hw=_v(r.get("horse_weight"), 0), hd=_v(r.get("weight_diff"), 0), od=_v(r.get("odds_win")), pop=_v(r.get("market_rank"), 0), pl=[_v(r.get("odds_place_lo")), _v(r.get("odds_place_hi"))],
                l1=_v(r.get("last_race_finish"), 0), l2=_v(r.get("prev2_finish"), 0), r5=_v(r.get("recent5_avg_finish")), r5t=_v(r.get("recent5_top3rate"), 2),
                cs=_v(r.get("career_starts"), 0), cw=_v(r.get("career_winrate"), 3), ct=_v(r.get("career_top3rate"), 3), da=_v(r.get("dist_aptitude_top3rate"), 3),
                ds=_v(r.get("days_since_last"), 0), jw=_v(r.get("jockey_winrate"), 3), mk=str(r.get("mark") or "") if str(r.get("mark") or "") != "nan" else "",
                t3=_v(r.get("mm_top3"), 4),
                fs=_v(r.get("fin_std5"), 2), ag=_v(r.get("agrk5"), 1),
                cs=_v(r.get("career_starts"), 0), ag_y=_v(r.get("age"), 0))   # 12/27: JRAでの出走数・年齢(海外馬の見分け用)   # 12/26: オッズ込みの3着内率(market_model.py)。ページの3着内率・複勝の期待値はこれを使う(なければ3連単の確率から)


def _info(r):
    return dict(dist=_v(r.get("distance"), 0), surf=str(r.get("surface") or ""), baba=str(r.get("baba") or "") if str(r.get("baba")) != "nan" else "",
                cls=str(r.get("race_class") or ""), n=_v(r.get("field_size"), 0), name=str(r.get("race_name") or ""))


def build_data(df, tan, today, res=None, extra=None):
    races = []
    tracks = sorted(df["track_code"].astype(str).str.zfill(2).unique())
    for rid, g in df.groupby("race_id"):
        g = g.sort_values("umaban")
        col = "mm_win" if ("mm_win" in g.columns and g["mm_win"].notna().all()) else "pred_win_norm"
        p = {int(u): float(v) for u, v in zip(g["umaban"], g[col]) if pd.notnull(v)}
        z = sum(p.values())
        if len(p) < 3 or not z:
            continue
        p = {k: v / z for k, v in p.items()}
        od = (tan.get(str(rid)) or {}).get("odds") or {}
        j = []
        # 12/12: 2着・3着は人気馬を割り引く(ハーヴィル式のままだと、人気馬の3着内率が高すぎ・人気薄が低すぎた。
        #   2023〜2026年の約1.3万レース(オッズからの1着率)で、3着内率88%と出た馬が実際は78〜80%、7%の馬が9.5〜9.8%。
        #   2着は1着率^0.838、3着は^0.713 で分けると、23〜24年・25〜26年とも実際とほぼ同じ(86%→83〜84%、7%→7%))
        a2 = {k: v ** 0.838 for k, v in p.items()}; a3 = {k: v ** 0.713 for k, v in p.items()}
        S2, S3 = sum(a2.values()), sum(a3.values())
        for a, b, c in itertools.permutations(p, 3):
            d2, d3 = S2 - a2[a], S3 - a3[a] - a3[b]
            if d2 <= 0 or d3 <= 0:
                continue
            q = p[a] * a2[b] / d2 * a3[c] / d3
            o = od.get(f"{a}-{b}-{c}")
            j.append([a, b, c, round(q * 1e5), round(float(o), 1) if o else 0])
        tc = str(g["track_code"].iloc[0]).zfill(2)
        races.append(dict(
            k=str(rid), v=TRACK_NAMES.get(tc, tc), vi=tracks.index(tc), no=int(g["race_number"].iloc[0]),
            t=str(g["race_name"].iloc[0]) if "race_name" in g.columns else "", dl=str(g["post_time"].iloc[0] or ""),
            mode="odds" if od else ("yoso" if ("odds_src" in g.columns and (g["odds_src"].astype(str) == "yoso").any()) else "ai"), g=0, res=(res or {}).get(str(rid)),
            o3f=((extra or {}).get("trio") or {}).get(str(rid), {}), ou=((extra or {}).get("uren") or {}).get(str(rid), {}),
            ow=((extra or {}).get("wide") or {}).get(str(rid), {}),
            cars=[[int(r["umaban"]), str(r.get("horse") or ""), str(r.get("jockey") or "")] for _, r in g.iterrows()],
            ent=[_ent(r) for _, r in g.iterrows()], info=_info(g.iloc[0]),
            col={str(int(r["umaban"])): WAKU_COLORS.get(int(r["waku"]) if pd.notnull(r.get("waku")) else 0, ("#888", "#fff")) for _, r in g.iterrows()},
            j=j))
    races.sort(key=lambda r: (r["vi"], r["no"]))
    now = datetime.datetime.now(JST)
    return dict(date=today, updated=now.strftime("%H:%M"), races=races, auto={})


def write(pred_csv, site):
    df = pd.read_csv(pred_csv, dtype={"race_id": str})
    today = datetime.datetime.now(JST).date().isoformat()
    if "race_date" in df.columns:
        d = df[df["race_date"].astype(str).str[:10] >= today]
        df = d if len(d) else df
    day = str(df["race_date"].astype(str).str[:10].min()) if "race_date" in df.columns and len(df) else today
    df = df[df["race_date"].astype(str).str[:10] == day] if "race_date" in df.columns else df
    try:
        with open(os.path.join(site, "odds_history", f"tan_latest_{day}.json"), encoding="utf-8") as f:
            tan = json.load(f)
    except (OSError, ValueError):
        tan = {}
    # 12/5: 終わったレースの結果(1〜3着)。live_results.py が history/results_<日付>.csv に書く
    res = {}
    try:
        r = pd.read_csv(os.path.join(site, "history", f"results_{day}.csv"), dtype={"race_id": str})
        r["finish"] = pd.to_numeric(r["finish"], errors="coerce")
        for rid, g in r[r["finish"].between(1, 3)].groupby("race_id"):
            g = g.sort_values("finish")
            if list(g["finish"])[:3] == [1, 2, 3]:
                res[str(rid)] = [int(x) for x in g["umaban"][:3]]
    except (OSError, ValueError, KeyError):
        pass
    # 12/12: 払戻(live_results.py / fetch_results.py が history/payouts_<日付>.csv に書く) → res = {order, pay(3連単), p3f(3連複)}
    try:
        pp = pd.read_csv(os.path.join(site, "history", f"payouts_{day}.csv"), dtype={"race_id": str})
        for rid, g in pp.groupby("race_id"):
            if str(rid) not in res:
                continue
            m = lambda bt: int(g.loc[g["bet_type"] == bt, "payout"].max()) if (g["bet_type"] == bt).any() else None  # noqa: E731
            res[str(rid)] = {"order": res[str(rid)], "pay": m("3連単"), "p3f": m("3連複"), "pu": m("馬連")}
    except (OSError, ValueError, KeyError):
        pass
    # 12/5: 3連複(trio_latest)・馬連とワイド(latest_<日付>.csv)のオッズも(おまかせ・フォーメの券種切り替え用)
    extra = {"trio": {}, "uren": {}, "wide": {}}
    try:
        with open(os.path.join(site, "odds_history", f"trio_latest_{day}.json"), encoding="utf-8") as f:
            for rid, v in json.load(f).items():
                extra["trio"][str(rid)] = {"-".join(map(str, sorted(int(x) for x in k.split("-")))): round(float(o), 1) for k, o in (v.get("odds") or {}).items()}
    except (OSError, ValueError):
        pass
    try:
        lt = pd.read_csv(os.path.join(site, "odds_history", f"latest_{day}.csv"), dtype={"race_id": str, "combo": str})
        for (rid, bet), g in lt.groupby(["race_id", "bet"]):
            key = {"馬連": "uren", "ワイド": "wide"}.get(bet)
            if key:
                extra[key][str(rid)] = {"-".join(map(str, sorted(int(x) for x in c.split("-")))): round(float(o), 1)
                                        for c, o in zip(g["combo"], g["odds"]) if pd.notnull(o)}
    except (OSError, ValueError, KeyError):
        pass
    data = build_data(df, tan, day, res, extra)
    with open(os.path.join(site, "aite_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(HERE, "aite_page.html"), encoding="utf-8") as f:
        page = f.read()
    with open(os.path.join(site, "aite.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("__COLORS__", "{}"))
    # 12/6: ボートと同じ作りの新しいページ(new.html)。aite_data.json を読んで動く(枠の色はレースごとの col)
    try:
        with open(os.path.join(HERE, "ui_page.html"), encoding="utf-8") as f:
            tpl = f.read()
        cfg = dict(name="JRA AI", unit="馬", old="index.html", rate={"3t": 0.725, "3f": 0.75, "2f": 0.775, "wide": 0.775},
                   bts=["3t", "3f", "2f", "wide"], colors={})
        for fn in ("new.html", "index.html"):   # 12/6: 新しいページをトップ(index.html)にする(元のページはやめた)
            with open(os.path.join(site, fn), "w", encoding="utf-8") as f:
                f.write(tpl.replace("/*CFG*/null", json.dumps(cfg, ensure_ascii=False)))
    except OSError as e:
        print(f"[WARN] new.html: {e}")
    print(f"[INFO] AI相手選び: {len(data['races'])}レース(3連単オッズあり {sum(1 for r in data['races'] if r['mode'] == 'odds')})")


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2])
