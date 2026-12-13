"""
香港の今日(明日)の全レースを、香港AIで予想して、JRAと同じ形のページ用データ(aite_data.json)にする。GitHubの実行環境で動かす。
  python tools/hk/hk_predict.py 2026-12-13 ST <hkdataのフォルダ> <モデルのフォルダ> <出力フォルダ>
- 出走表: HKJC の RaceCard.aspx
- レーティング: 香港の馬は香港のレーティング、遠征馬は国際レーティング+(同じレースの香港馬の「香港−国際」の差の中央値)
- オッズ: JRAが売るレース(香港スプリント・マイル・カップなど)は JRA の海外発売ページの単勝オッズ。それ以外はAIだけ
"""
import datetime as dt
import itertools
import json
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hk_model import FEATS, build, load, softmax_by  # noqa: E402
from parse_card import parse_card  # noqa: E402

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
CARD = "https://racing.hkjc.com/racing/information/English/Racing/RaceCard.aspx"
# JRAの海外発売ページ(香港国際競走)。レース名 → ページの名前
JRA_PAGES = {"HONG KONG SPRINT": "sprint", "HONG KONG MILE": "mile", "HONG KONG CUP": "cup", "HONG KONG VASE": "vase"}
JA_NAME = {"HONG KONG SPRINT": "香港スプリント(G1)", "HONG KONG MILE": "香港マイル(G1)", "HONG KONG CUP": "香港カップ(G1)", "HONG KONG VASE": "香港ヴァーズ(G1)"}
COLORS = {i: c for i, c in enumerate([("#fff", "#111"), ("#111", "#fff"), ("#D33", "#fff"), ("#1E5BC6", "#fff"), ("#F2C200", "#111"), ("#1C8F3A", "#fff"), ("#F28A1C", "#111"),
                                       ("#E9A3C9", "#111"), ("#888", "#fff"), ("#7B3FB0", "#fff"), ("#0BB", "#111"), ("#7a5230", "#fff"), ("#9c3", "#111"), ("#036", "#fff"), ("#c06", "#fff")], 1)}


def get(url, params=None, enc=None):
    for i in range(3):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=30)
            if r.status_code == 200:
                return r.content.decode(enc, "ignore") if enc else r.text
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * i)
    return None


def jra_odds(day, name):
    """JRAの海外発売ページの単勝オッズ {馬番: (オッズ, 人気, カナ名)}。まだ出ていなければ {}"""
    key = next((v for k, v in JRA_PAGES.items() if k in name.upper()), None)
    if not key:
        return {}, None
    url = f"https://jra.jp/keiba/overseas/race/{day[:4]}hkir/{key}/syutsuba.html"
    h = get(url, enc="cp932")
    if not h or "overseas" not in h:
        return {}, url
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(h, "html.parser")
    t = next((t for t in soup.find_all("table") if "overseas" in (t.get("class") or [])), None)
    out = {}
    for r in (t.find_all("tr")[1:] if t else []):
        c = r.find_all("td")
        if len(c) < 2:
            continue
        no = re.sub(r"\D", "", c[0].get_text(strip=True))
        tx = c[1].get_text(" ", strip=True)
        m = re.search(r"^(\S+)\s+(\d+(?:\.\d)?)\s*\(\s*(\d+)\s*番人気", tx)
        cn = re.search(r"\(([A-Z]{2,3})\)\s*父", tx)   # 調教国
        kana = tx.split()[0] if tx else ""
        if no:
            out[int(no)] = (float(m.group(2)) if m else None, int(m.group(3)) if m else None, kana, cn.group(1) if cn else "")
    return out, url


def nk_odds(day, rno):
    """netkeiba の海外レース(JRAが売るもの)の単勝オッズ。発売前は予想オッズ(status=yoso)。
    戻り値 ({馬番: (オッズ, 人気, カナ名, "JPN" か "")}, status)。レースIDは 2026H10201<R>(12/13 香港国際競走で確認)"""
    import json as _j
    rid = f"{day[:4]}H10201{rno:02d}"
    h = get(f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={rid}&type=1&action=init")
    try:
        js = _j.loads(h or "{}")
    except ValueError:
        return {}, ""
    od = ((js.get("data") or {}) if isinstance(js.get("data"), dict) else {}).get("odds") or {}
    win = {}
    for k, v in (od.get("1") or {}).items():
        try:
            win[int(k)] = float(v[0] if isinstance(v, list) else v)
        except (ValueError, TypeError):
            pass
    if not win:
        return {}, ""
    # 調教国: 出馬表の厩舎が「美浦」「栗東」なら日本馬
    jp, kana = set(), {}
    sh = get(f"https://race.netkeiba.com/race/shutuba_abroad.html?race_id={rid}", enc="utf-8")
    if sh:
        from bs4 import BeautifulSoup
        for tr in BeautifulSoup(sh, "html.parser").select("tr.HorseList"):
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(tds) < 8:
                continue
            try:
                no = int(tds[1])
            except ValueError:
                continue
            kana[no] = tds[3].split()[0] if tds[3] else ""
            if any(("美浦" in t or "栗東" in t) for t in tds[5:9]):
                jp.add(no)
    rk = {k: i + 1 for i, k in enumerate(sorted(win, key=win.get))}
    return {k: (v, rk[k], kana.get(k, ""), "JPN" if k in jp else "") for k, v in win.items()}, str(js.get("status") or "")


def joint(p):
    """1着率 → 3連単の確率(2着は^0.838、3着は^0.713 で人気馬を割り引く。JRAと同じ)"""
    a2 = {k: v ** 0.838 for k, v in p.items()}; a3 = {k: v ** 0.713 for k, v in p.items()}
    S2, S3 = sum(a2.values()), sum(a3.values())
    out = []
    for a, b, c in itertools.permutations(p, 3):
        d2, d3 = S2 - a2[a], S3 - a3[a] - a3[b]
        if d2 > 0 and d3 > 0:
            out.append((a, b, c, p[a] * a2[b] / d2 * a3[c] / d3))
    return out


def main():
    day, venue, hkdata, mdir, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(mdir, "hk_model.json")))
    model = lgb.Booster(model_file=os.path.join(mdir, "hk_win.txt"))
    runs, races, hh = load(hkdata)
    cards, infos = [], {}
    for n in range(1, 13):
        h = get(CARD, {"RaceDate": day.replace("-", "/"), "Racecourse": venue, "RaceNo": n})
        if not h:
            continue
        info, rs = parse_card(h, n)
        print(n, info.get("name"), info.get("time"), info.get("dist"), info.get("going"), len(rs), flush=True)
        if not info.get("name"):
            open(os.path.join(out, f"card_{n}.html"), "w", encoding="utf-8").write(h)   # 読めなかった出走表を確認用に残す
        if not rs:
            continue
        infos[n] = info
        df = pd.DataFrame(rs)
        df["intl"] = pd.to_numeric(df["intl_rtg"], errors="coerce"); df["hk"] = pd.to_numeric(df["rtg"], errors="coerce")
        off = (df["hk"] - df["intl"]).median()
        df["rtg"] = df["hk"].fillna(df["intl"] + (off if off == off else 0))
        df = df.assign(date=day, venue=venue, rno=n, cls=info.get("cls", ""), dist=info.get("dist"), course=info.get("surface", "Turf"),
                       rt_hi=info.get("rt_hi"), name=info.get("name", ""), pla=None, odds=None, lbw=None, runpos=None, time_=None)
        cards.append(df)
        time.sleep(0.5)
    card = pd.concat(cards, ignore_index=True)
    keep = ["date", "venue", "rno", "no", "horse", "code", "jockey", "trainer", "wt", "hwt", "draw", "rtg", "cls", "dist", "course", "rt_hi", "name", "pla", "odds", "lbw", "runpos"]
    r = build(runs, races, hh, card=card[keep])
    t = r[r["date"] == pd.Timestamp(day)].copy()
    t["ai"] = softmax_by(np.log(model.predict(t[FEATS]).clip(1e-6)), t["rid"])
    w = spec["w"]
    R = []
    for n, g in t.groupby("rno"):
        info = infos[n]; g = g.sort_values("no")
        od, url = jra_odds(day, info.get("name", ""))
        src = "JRA"
        if not od and (not info.get("name") or any(k in info.get("name", "").upper() for k in JRA_PAGES)):   # レース名が読めなかったときも試す
            od, st = nk_odds(day, n)   # JRAのページがまだなら netkeiba(発売前は予想オッズ)
            src = "予想オッズ" if st == "yoso" else "netkeiba"
        nums = [int(x) for x in g["no"]]
        ai = dict(zip(nums, g["ai"]))
        mode = "ai"
        if od and all(od.get(k, (None,))[0] for k in nums):
            # JRAの売り場は日本馬が買われすぎ: 2024〜2026年にJRAが売った香港の10レースで、日本で調教された馬の(オッズからの1着率)は
            # 香港の売り場の約2倍(log比 +0.67、21頭で1勝もしていない)。日本馬は exp(-0.67) 倍して、香港の売り場の見方に直す
            q = {k: (1 / od[k][0]) * (np.exp(-0.67) if od[k][3] == "JPN" else 1.0) for k in nums}; s = sum(q.values()); q = {k: v / s for k, v in q.items()}
            z = {k: w[0] * np.log(q[k]) + w[1] * np.log(max(ai[k], 1e-6)) for k in nums}
            m = max(z.values()); e = {k: np.exp(v - m) for k, v in z.items()}; s = sum(e.values()); p = {k: v / s for k, v in e.items()}
            mode = "yoso" if src == "予想オッズ" else "odds"
        else:
            p = ai
        print(n, "オッズ", src if od else "なし", len(od or {}), mode, flush=True)
        J = joint(p)
        hm = info.get("time", "00:00"); hh_, mm_ = map(int, hm.split(":")); jst = f"{(hh_ + 1) % 24:02d}:{mm_:02d}"
        crd = card[card["rno"] == n].set_index(card[card["rno"] == n]["no"].astype(int))
        cars, ent = [], []
        for k in nums:
            c = crd.loc[k]; kana = (od.get(k) or (None, None, ""))[2] if od else ""
            nm = (kana + " " if kana else "") + str(c["horse"]).title()
            cars.append([k, nm, str(c["jockey"])])
            gg = g[g["no"] == k].iloc[0]
            ent.append(dict(c=k, w=k, sa=f'{ {"g": "セ", "h": "牡", "c": "牡", "m": "牝", "f": "牝", "r": "牡"}.get(str(c.get("sex", "")).lower(), "") }{c.get("age", "")}',
                            kg=round(float(c["wt"]) * 0.4536, 1) if str(c["wt"]).isdigit() else None, hw=round(float(c["hwt"]) * 0.4536) if str(c["hwt"]).isdigit() else None,
                            od=(od.get(k) or (None,))[0] if od else None, pop=(od.get(k) or (None, None))[1] if od else None,
                            l1=int(str(c["last6"]).split("/")[-1]) if re.match(r"^\d+(/\d+)*$", str(c["last6"])) else 0,
                            cs=int(gg["n_runs"]) if gg["n_runs"] == gg["n_runs"] else 0, rt=int(gg["rtg"]) if gg["rtg"] == gg["rtg"] else None,
                            ds=int(c["days"]) if str(c["days"]).isdigit() else 0, jw=round(float(gg["jk_wr"]), 3) if gg["jk_wr"] == gg["jk_wr"] else None,
                            vis=int(gg["visitor"]), dr=int(c["draw"]) if str(c["draw"]).isdigit() else None, mk=""))
        name = next((v for kk, v in JA_NAME.items() if kk in info.get("name", "").upper()), info.get("name", "").title())
        R.append(dict(k=f"{day.replace('-', '')}{venue}{n:02d}", v="沙田" if venue == "ST" else "ハッピーバレー", vi=0, no=n, t=name, dl=jst, mode=mode, g=0, res=None,
                      o3f={}, ou={}, ow={}, cars=cars, ent=ent, col={str(k): COLORS.get(k, ("#eee", "#111")) for k in nums},
                      info=dict(dist=info.get("dist"), surf="芝" if info.get("surface", "Turf") == "Turf" else "AW", baba=info.get("going", ""), cls=info.get("cls", ""), n=len(nums), name=info.get("name", "")),
                      jra=bool(od), j=[[a, b, c, round(q * 1e5), 0] for a, b, c, q in J]))
    data = dict(date=day, updated=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M"), races=R, auto={}, model=spec.get("report"))
    json.dump(data, open(os.path.join(out, "aite_data.json"), "w"), ensure_ascii=False)
    print(len(R), "races", [(x["no"], x["mode"]) for x in R])


if __name__ == "__main__":
    main()
