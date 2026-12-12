"""
JRA「印刷用」(print.html): その日の全レースの予想を、A4の紙に印刷・PDF保存できる形にまとめる。
generate_html.py が予想ページを作るたびに一緒に作る(オッズ更新のたびに最新になる)。

画面でレース番号をタップして印刷するレースを選ぶ(まとめて: 全部/AI買い目/荒れそう/発走前、競馬場ごとに全部/外す)。
選択はブラウザに覚えておく。「選んだレースをPDFにする」で、GitHubで作ったレースごとのPDF(pdf/r/)を
スマホ側でつなげて1つのPDFにする(スマホ・アプリ内ブラウザは印刷画面が開かないことが多いため)。「ブラウザで印刷」は従来どおり印刷画面を開く。
各レース: 発走・レース名・3連複の万馬券率と配当の目安・AI買い目(対象のとき)・出走表(印・枠・馬番・馬名・騎手・
人気・単勝・馬体重・AI1着率・AI3着内率・妙味)と、手書き用の「メモ」欄。
"""
import html as _html
import json
import os
import math

import numpy as np
import pandas as pd

from ai_bets import evaluate_all
from manbaken import load_params as load_manbaken, market_view, market_view_trifecta

WAKU_COLORS = {1: ("#fff", "#222"), 2: ("#222", "#fff"), 3: ("#d33", "#fff"), 4: ("#2a6ad1", "#fff"),
               5: ("#e8c31a", "#222"), 6: ("#2c9a4b", "#fff"), 7: ("#f08a24", "#fff"), 8: ("#f19ec2", "#222")}


def _f(v, fmt="{:.1f}", empty=""):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return empty
    return empty if math.isnan(x) else fmt.format(x)


def _manbaken(g, trio, prm):
    rid = str(g["race_id"].iloc[0])
    v = market_view_trifecta(trio[rid]["odds"]) if rid in (trio or {}) else None
    if v is None and "odds_win" in g.columns:
        o = pd.to_numeric(g["odds_win"], errors="coerce")
        o = o[o > 0]
        if len(o) >= 5 and len(o) >= 0.8 * len(g):
            v = market_view(o.tolist(), prm)
    return v


def _card(rid, g, trio, prm, past=None, bias=None, ped=None, pairs=None):
    g = g.sort_values("umaban")
    f0 = g.iloc[0]
    post = str(f0.get("post_time", "") or "")
    mv = _manbaken(g, trio, prm)
    man_txt = (f'3連複の万馬券率 <b>{mv["man"]:.0%}</b>　配当の目安 <b>{mv["q50"]:,.0f}円</b>'
               f'(半分は {mv["q25"]:,.0f}〜{mv["q75"]:,.0f}円)' if mv else "万馬券率: オッズ待ち")
    names = dict(zip(g["umaban"].astype(int), g["horse"]))
    bets = []
    try:
        for e in evaluate_all(g.sort_values("pred_win_rank")):
            if e["status"] == "対象":
                bets.append(f'<b>[{_html.escape(e["rule"].label)}]</b> {_html.escape(e["desc"])}：'
                            + " ".join(f'<span class="cb">{c}</span>' for c in e["tickets"]))
    except Exception:  # noqa: BLE001
        pass
    bet_html = ('<div class="pp-bet">' + "<br>".join(bets) + "</div>") if bets else ""
    flags = ["bet"] if bets else []
    if mv and mv["man"] >= 0.5:
        flags.append("are")
    def gv(r, c):
        v = r.get(c) if c in r.index else None
        try:
            return None if v is None or (isinstance(v, float) and math.isnan(v)) else v
        except TypeError:
            return v

    def style(x):
        if x is None:
            return ""
        return "逃先" if x < 0.30 else ("好位" if x < 0.50 else ("中団" if x < 0.70 else "差追"))

    def pct(x, d=0):
        return "" if x is None else f"{float(x) * 100:.{d}f}%"

    def kv(k, v, strong=False):
        return f'<span class="kv"><i>{k}</i><b class="{"hl" if strong else ""}">{v}</b></span>'

    def run_cell(x):
        """近走1つ分: 左に大きく着順、右に3行(日付・場・クラス・距離馬場 / 頭数・馬番・人気・騎手斤量 / タイム差・上り・通過・体重)"""
        if not x:
            return '<td class="run none"></td>'
        fin = x.get("fin")
        fcls = "f1" if fin == 1 else ("f23" if fin in (2, 3) else ("f45" if fin in (4, 5) else ""))
        fin_txt = str(fin) if isinstance(fin, int) else _html.escape(str(fin or "-"))[:2]
        n, ub, pop = x.get("n"), x.get("ub"), x.get("pop")
        l1 = f'{_html.escape(x.get("d", "")[3:])} {_html.escape(x.get("v", ""))} {_html.escape(x.get("sd", ""))}{_html.escape(x.get("baba", ""))} <b>{_html.escape(x.get("cls", "")[:6])}</b>'
        l2 = (f'{n or "-"}頭{ub or "-"}番 <span class="{"pp1" if pop == 1 else ""}">{pop or "-"}人</span> '
              f'{_html.escape(x.get("jky", ""))}{_f(x.get("kin"), "{:.0f}")}')
        diff = x.get("diff")
        dtxt = "" if diff is None else (f'<span class="dw">{diff:+.1f}</span>' if diff < 0 else f'({diff:.1f})')
        l3r = x.get("l3r")
        l3 = (f'上{_f(x.get("l3f"))}<span class="{"l3top" if l3r and l3r <= 3 else ""}">{"①②③"[l3r - 1] if l3r and l3r <= 3 else (f"[{l3r}]" if l3r else "")}</span>'
              if x.get("l3f") else "")
        hw = f'{x["hw"]}' + (f'({x["hwd"]:+d})' if x.get("hwd") is not None else "") if x.get("hw") else ""
        l3line = f'{_html.escape(x.get("t", ""))}{dtxt} {l3} {_html.escape(x.get("pas", ""))} {hw}'
        return (f'<td class="run"><div class="rw"><span class="fin {fcls}">{fin_txt}</span>'
                f'<span class="rl"><span>{l1}</span><span>{l2}</span><span>{l3line}</span></span></div></td>')

    from track_bias import favored as _fav

    def blood_html(horse):
        b = (ped or {}).get(str(horse)) or {}
        if not b.get("sire"):
            return ""
        return f'<div class="bl">父{_html.escape(b["sire"])} 母父{_html.escape(b.get("damsire") or "-")}</div>'

    def place_html(r):
        lo, hi = r.get("odds_place_lo"), r.get("odds_place_hi")
        if lo is None or pd.isna(lo):
            return ""
        return f'<div class="plc">複{float(lo):.1f}{"-" + format(float(hi), ".1f") if hi is not None and pd.notna(hi) and float(hi) != float(lo) else ""}</div>'
    b = (bias or {}).get(str(rid)) or {}
    # スピード指数(過去3走の最高)のレース内順位。上位3頭を赤に
    sb_rank = {}
    if "s_best3" in g.columns:
        _sb = pd.to_numeric(g["s_best3"], errors="coerce")
        sb_rank = {int(u): int(k) for u, k in zip(g["umaban"], _sb.rank(ascending=False, method="min").fillna(99))}
    l3z_rank = {}
    if "l3z_best3" in g.columns:
        _lz = pd.to_numeric(g["l3z_best3"], errors="coerce")
        l3z_rank = {int(u): int(k) for u, k in zip(g["umaban"], _lz.rank(ascending=False, method="min").fillna(99))}
    from honmei_tags import race_tags
    _tags = race_tags(g)
    # 12/12: サイト(レース画面)と同じ数字にする。サイトの1着率 = オッズ込みの1着率(mm_win、無ければAIの1着率)、印はその順に◎○▲△×
    _sp = pd.to_numeric(g["mm_win"], errors="coerce") if ("mm_win" in g and pd.to_numeric(g["mm_win"], errors="coerce").notna().all()) else pd.to_numeric(g["pred_win_norm"], errors="coerce")
    _sp = (_sp / _sp.sum()) if _sp.sum() else _sp
    site_p = {int(u): float(v) for u, v in zip(g["umaban"], _sp.fillna(0))}
    _ord = sorted(site_p, key=lambda u: -site_p[u]); site_mk = {u: m for u, m in zip(_ord, ["◎", "○", "▲", "△", "×"])}
    # 3着内率もサイトと同じ作り方(aite.py と同じ。12/12: 2着は1着率^0.838、3着は^0.713 で人気馬を割り引く)
    site_t3 = {u: 0.0 for u in site_p}
    _a2 = {u: v ** 0.838 for u, v in site_p.items()}; _a3 = {u: v ** 0.713 for u, v in site_p.items()}
    _S2, _S3 = sum(_a2.values()), sum(_a3.values())
    for a in site_p:
        pa = site_p[a]
        if pa <= 0: continue
        site_t3[a] += pa
        for b_ in site_p:
            if b_ == a or _S2 - _a2[a] <= 0: continue
            pb = _a2[b_] / (_S2 - _a2[a]); site_t3[b_] += pa * pb
            for c_ in site_p:
                d3 = _S3 - _a3[a] - _a3[b_]
                if c_ in (a, b_) or d3 <= 0: continue
                site_t3[c_] += pa * pb * _a3[c_] / d3
    rows = ""
    for i, (_, r) in enumerate(g.iterrows()):
        w = int(r["waku"]) if pd.notna(r.get("waku")) else 0
        bg, fg = WAKU_COLORS.get(w, ("#eee", "#222"))
        hw, wd = gv(r, "horse_weight"), gv(r, "weight_diff")
        hw_txt = (f'{_f(hw, "{:.0f}")}' + (f'({_f(wd, "{:+.0f}")})' if wd is not None else "")) if hw is not None else ""
        top = _ord and int(r["umaban"]) == _ord[0]
        mk = site_mk.get(int(r["umaban"]), "")
        vt = str(gv(r, "value_tag") or "")
        vcls = "v-hot" if "大" in vt else ("v-ok" if "あり" in vt else ("v-bad" if "過剰" in vt else ""))
        sexage = f'{gv(r, "sex") or ""}{_f(gv(r, "age"), "{:.0f}")}'
        kc = gv(r, "weight_carry_change_from_last")
        kin = _f(gv(r, "weight_carry"), "{:.0f}") + (f'({_f(kc, "{:+.0f}")})' if kc not in (None, 0) else "")
        pr = (past or {}).get(str(r["horse"])) or {}
        trainer = pr.get("trainer", "")
        runs = (pr.get("runs") or [])[:4]
        # 成績の欄
        st = []
        cs = gv(r, "career_starts")
        if cs:
            cw = gv(r, "career_winrate") or 0
            c3 = gv(r, "career_top3rate")
            st.append(f'通算 <b>{_f(cs, "{:.0f}")}戦{round(cw * float(cs))}勝</b>' + (f' 複{pct(c3)}' if c3 is not None else ""))
        elif not runs:
            st.append("<b>初出走</b>")
        ds = gv(r, "dist_aptitude_starts")
        if ds:
            dt = gv(r, "dist_aptitude_top3rate") or 0
            st.append(f'同距離 {_f(ds, "{:.0f}")}戦 <b class="{"hl" if dt >= 0.5 else ""}">複{pct(dt)}</b>')
        dd, dc = gv(r, "days_since_last"), gv(r, "distance_change_from_last")
        if dd is not None:
            st.append(f'間隔{_f(dd, "{:.0f}")}日' + (f' 距離{_f(dc, "{:+.0f}")}' if dc not in (None, 0) else ""))
        jw, tw = gv(r, "jockey_winrate"), gv(r, "trainer_winrate")
        if jw is not None or tw is not None:
            st.append(f'騎{pct(jw)} 厩{pct(tw)}')
        sb, s1v = gv(r, "s_best3"), gv(r, "s1")
        if sb is not None:
            iv = int(np.clip(round(50 + 10 * float(sb)), 0, 99))
            hot = sb_rank.get(int(r["umaban"]), 99) <= 3
            st.insert(0, f'指数 <b class="{"hl" if hot else ""}">{iv}</b>' + (f'<small>(前走{int(np.clip(round(50 + 10 * float(s1v)), 0, 99))})</small>' if s1v is not None else ""))
        ev = gv(r, "expected_value")
        pw = site_p.get(int(r["umaban"]), 0.0)   # サイトと同じ1着率(オッズ込み)
        pa = float(r.get("pred_win_norm", 0) or 0)
        mm_txt = f' AIだけ{_f(pa * 100, "{:.0f}")}%' if abs(pa - pw) >= 0.005 else ""
        p3 = site_t3.get(int(r["umaban"]), float(r.get("pred_top3_norm", 0) or 0))   # サイトと同じ3着内率
        bar = f'<span class="bar"><span style="width:{min(pw * 250, 100):.0f}%"></span></span>'
        ks = style(gv(r, "recent5_style_ratio"))
        # 成績の欄
        #   1行目: スピード指数・上がりの速さ / 2行目(2レースで1枚では省く): 通算・同距離
        #   3行目: 前走と近3走の最良の着差・間隔 / 4行目(2レースで1枚では省く): 騎手・厩舎の勝率
        def _pick(keys):
            return " ".join(x for x in st if any(x.startswith(k) for k in keys))
        l3z = gv(r, "l3z_best3")
        up = (f' 上り<b class="{"hl" if l3z_rank.get(int(r["umaban"]), 99) <= 3 else ""}">{float(l3z):+.1f}</b>'
              if l3z is not None else "")
        diffs = [x.get("diff") for x in runs[:3] if x.get("diff") is not None]
        def _d(v):
            return "勝" if v <= 0 else f"{v:.1f}"
        mg = (f'着差 前<b class="{"hl" if diffs[0] <= 0.2 else ""}">{_d(diffs[0])}</b>' +
              (f' 最良{_d(min(diffs))}' if len(diffs) > 1 else "")) if diffs else ""
        gap = _pick(("間隔",))
        stat_lines = [(_pick(("指数",)) + up, ""), (_pick(("通算", "<b>初出走", "同距離")), "stc"),
                      (" ".join(x for x in (mg, gap) if x), ""), (_pick(("騎",)), "stc")]
        stat_html = "".join(f'<div class="{c}">{t}</div>' for t, c in stat_lines if t)
        cls = ("top " if top else "") + ("odd" if i % 2 else "even")
        pop = _f(r.get("market_rank"), "{:.0f}")
        run_cells = "".join(run_cell(runs[k] if k < len(runs) else None) for k in range(4))
        _t = _tags.get(int(r["umaban"]))
        _tg = f'<span class="ptag {_t[1]}">{_t[0]}</span>' if _t else ""
        rows += (f'<tr class="{cls}"><td class="mk mk-{_html.escape(str(mk))}">{_html.escape(str(mk))}{_tg}</td>'
                 f'<td class="c"><span class="wk" style="background:{bg};color:{fg};">{w or ""}</span></td>'
                 f'<td class="c ub {({True: "bfav", False: "bunf"}).get(_fav(r["umaban"], len(g), b.get("side")), "")}">{int(r["umaban"])}</td>'
                 f'<td class="horse"><div class="nm">{_html.escape(str(r["horse"]))}</div>'
                 f'<div class="hs">{_html.escape(sexage)} {kin} <b>{_html.escape(str(r.get("jockey") or ""))}</b>'
                 f'{" ・" + _html.escape(trainer) if trainer else ""} {hw_txt}{" ・" + ks if ks else ""}</div>'
                 f'{blood_html(r["horse"])}</td>'
                 f'<td class="c sep od"><div class="popn {"pp1" if pop == "1" else ""}">{pop}<small>人気</small></div><div class="b">{_f(r.get("odds_win"))}</div>{place_html(r)}</td>'
                 f'<td class="sep ai"><div><b>{_f(pw * 100)}</b><small>%</small> {bar} <span class="vt {vcls}">{_html.escape(vt)}</span></div>'
                 f'<div class="sm">複{_f(p3 * 100, "{:.0f}")}%{mm_txt} 期待<span class="{"evh" if ev is not None and float(ev) >= 1 else ""}">{_f(ev, "{:.2f}")}</span></div></td>'
                 f'<td class="sep stat">{stat_html}</td>'
                 f'{run_cells}<td class="memo"></td></tr>')
    # レースの条件
    surf, dist, baba = gv(f0, "surface"), gv(f0, "distance"), gv(f0, "baba")
    conds = [x for x in [f'{surf or ""}{_f(dist, "{:.0f}")}m' if dist is not None else "",
                         f'馬場 {baba}' if baba else "", f'{len(g)}頭'] if x]
    comp = gv(f0, "race_competitiveness")
    if comp is not None:
        conds.append(f'混戦度 {_f(comp, "{:.0f}")}')
    favp = gv(f0, "course_fav_win_pct")
    if favp is not None:
        conds.append(f'このコースの1番人気勝率 {_f(favp, "{:.0f}")}%')
    cond_html = "".join(f'<span class="tag">{_html.escape(c)}</span>' for c in conds)
    cst = _course_stats().get(f'{str(gv(f0, "track_code") or "").zfill(2)}_{surf}_{_f(dist, "{:.0f}")}')
    if cst and cst.get("nige_top3_pct") is not None:
        def _hi(v, others):
            return f'<b class="hl">{v:.0f}</b>' if v >= max(others) else f'{v:.0f}'
        wk = [cst.get(k) or 0 for k in ("inner_top3_pct", "mid_top3_pct", "outer_top3_pct")]
        ks = [cst.get(k) or 0 for k in ("nige_top3_pct", "senko_top3_pct", "sashi_top3_pct", "oikomi_top3_pct")]
        cond_html += (f'<span class="tag">コース傾向(3着内%) 枠 内{_hi(wk[0], wk)}・中{_hi(wk[1], wk)}・外{_hi(wk[2], wk)}'
                      f' / 逃{_hi(ks[0], ks)}・先{_hi(ks[1], ks)}・差{_hi(ks[2], ks)}・追{_hi(ks[3], ks)}</span>')
    if b.get("label"):
        cond_html += (f'<span class="tag bias-{ {"内": "in", "外": "out"}.get(b["side"], "flat") }">当日{_html.escape(b.get("surface", ""))}バイアス '
                      f'<b>{_html.escape(b["label"])}</b>({b["n"]}R分{"・緑の馬番が有利な側" if b["side"] else ""})</span>')
    _nm = {int(u): h for u, h in zip(g["umaban"], g["horse"])}
    top3 = "".join(f'<div class="t3"><b class="mk-{m}">{m}</b><span class="t3n">{u} {_html.escape(str(_nm.get(u, "")))}</span>'
                   f'<span class="t3p">{site_p[u] * 100:.0f}%</span></div>'
                   for m, u in zip(["◎", "○", "▲"], _ord[:3]))
    if mv:
        mcls = "hi" if mv["man"] >= 0.5 else ("lo" if mv["man"] < 0.2 else "")
        man_box = (f'<div class="box man {mcls}"><i>3連複の万馬券率</i><b>{mv["man"]:.0%}</b></div>'
                   f'<div class="box"><i>3連複の配当の目安</i><b>{mv["q50"]:,.0f}円</b>'
                   f'<small>半分は {mv["q25"]:,.0f}〜{mv["q75"]:,.0f}円</small></div>')
    else:
        man_box = '<div class="box"><i>3連複の万馬券率</i><b>-</b><small>オッズ待ち</small></div>'
    venue = str(f0.get("track_name", ""))
    rno = int(f0['race_number'])
    from hitrate import plan as _hp
    _h = _hp(g)
    hit_line = ("" if not _h else '<div class="pp-pop pp-hit"><i>的中率重視</i>' +
                "　／　".join(f'<b>{b}</b> {_html.escape(c)} <span>{p:.0%}</span>' for b, c, p in _h["items"]) + "</div>")
    from trio import plan as _tp, fmt as _tf
    _t = _tp(g)
    if _t:
        hit_line += ('<div class="pp-pop pp-hit"><i>3連複</i>' +
                     f'的中重視 <b>{_t["axis"]}軸→{"・".join(map(str, _t["second"]))}→{"・".join(map(str, [u for u in _t["third"] if u != _t["axis"]]))}</b> {len(_t["tickets"])}点'
                     + (f'　／　回収重視 <b>{" ".join(_tf(x) for x in _t["edge"])}</b> {len(_t["edge"])}点' if _t["edge"] else "") + "</div>")
    pop_html = ""
    if pairs is not None and not pairs.empty:
        pr = pairs[pairs["race_id"].astype(str) == str(rid)]
        parts = []
        for bet, n in (("馬連", 6), ("ワイド", 4)):
            t = pr[pr["bet"] == bet].dropna(subset=["odds"]).sort_values("odds").head(n)
            if len(t):
                parts.append(f'<b>{bet}</b> ' + "　".join(f'{_html.escape(str(x.combo))} <span>{float(x.odds):.1f}</span>' for x in t.itertuples()))
        if parts:
            pop_html = f'<div class="pp-pop"><i>人気の組</i>{"　／　".join(parts)}</div>'
    return f"""
    <div class="pp-card{" big" if len(g) >= 13 else ""}{" huge" if len(g) >= 16 else ""}" id="c{_html.escape(rid)}" data-rid="{_html.escape(rid)}" data-venue="{_html.escape(venue)}" data-flags="{' '.join(flags)}" data-post="{_html.escape(post)}">
      <div class="pp-head"><span class="rno">{_html.escape(venue)} <b>{rno}R</b></span>
        <span class="rname">{_html.escape(str(f0.get('race_name', '') or ''))}</span><span class="pp-post">発走 <b>{_html.escape(post)}</b></span></div>
      <div class="pp-cond">{cond_html}</div>
      <div class="pp-sum">{man_box}<div class="box ai3"><i>AIの上位(1着率)</i>{top3}</div></div>
      {pop_html}{hit_line}
      {bet_html}
      <table class="pp-t"><colgroup><col class="c-mk"><col class="c-wk"><col class="c-ub"><col class="c-h"><col class="c-od"><col class="c-ai"><col class="c-st">
      <col><col><col><col><col class="c-memo"></colgroup><thead><tr><th>印</th><th>枠</th><th>馬番</th><th>馬名 / 性齢 斤量 騎手・厩舎 馬体重 脚質 / 父・母父</th>
      <th class="sep">人気<br>単勝</th><th class="sep">1着%<br>複勝% 期待値</th><th class="sep">成績</th>
      <th class="sep">前走</th><th>2走前</th><th>3走前</th><th>4走前</th><th class="memo">メモ</th></tr></thead><tbody>{rows}</tbody></table>
    </div>"""


def short_name(nm):
    """チップ用の短いレース名: 「３歳以上１勝クラス」→「1勝C」、特別・重賞は名前"""
    import unicodedata
    nm = unicodedata.normalize("NFKC", str(nm or ""))
    for k, v in (("新馬", "新馬"), ("未勝利", "未勝利"), ("1勝クラス", "1勝C"), ("2勝クラス", "2勝C"), ("3勝クラス", "3勝C")):
        if nm.endswith(k) or nm == k:
            return v
    nm = nm.replace("ステークス", "S")
    return nm[:8]


_CST = None


def _course_stats():
    """data/course_stats.json(コースごとの枠・脚質の3着内率)"""
    global _CST
    if _CST is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "course_stats.json"), encoding="utf-8") as f:
                _CST = json.load(f)
        except (OSError, ValueError):
            _CST = {}
    return _CST


def build_print(df: pd.DataFrame, date_label: str, generated_at: str, trio: dict | None = None, past: dict | None = None, bias: dict | None = None,
                ped: dict | None = None, pairs: pd.DataFrame | None = None) -> str:
    prm = load_manbaken()
    sections, picker = "", ""
    df = df.copy()
    df["race_number"] = pd.to_numeric(df["race_number"], errors="coerce")
    for venue, gvn in df.groupby("track_name", sort=False):
        races = sorted(gvn.groupby("race_id"), key=lambda x: x[1]["race_number"].iloc[0])
        cards, chips = "", ""
        for rid, g in races:
            rid = str(rid)
            cards += _card(rid, g, trio, prm, past, bias, ped, pairs)
            mv = _manbaken(g.sort_values("umaban"), trio, prm)
            man = f'{mv["man"]:.0%}' if mv else "-"
            mcls = "hi" if mv and mv["man"] >= 0.5 else ("lo" if mv and mv["man"] < 0.2 else "")
            post = str(g["post_time"].iloc[0] or "") if "post_time" in g.columns else ""
            chips += (f'<label class="rc-chip {mcls}"><input type="checkbox" class="pp-r" value="{_html.escape(rid)}">'
                      f'<span><b>{int(g["race_number"].iloc[0])}R</b><small class="cn">{_html.escape(short_name(g["race_name"].iloc[0] if "race_name" in g.columns else ""))}</small><small>{_html.escape(post)}</small><i class="hc">{len(g)}頭</i><em>{man}</em></span></label>')
        v = _html.escape(str(venue))
        picker += (f'<div class="pp-vrow" data-venue="{v}"><div class="pp-vname">{v}'
                   f'<button type="button" class="mini" data-act="von">全部</button><button type="button" class="mini" data-act="voff">外す</button></div>'
                   f'<div class="pp-chips">{chips}</div></div>')
        sections += (f'<section class="pp-venue" data-venue="{v}"><h2>{v}　{_html.escape(date_label)}</h2>'
                     f'<div class="pp-grid">{cards}</div></section>')
    n = df["race_id"].nunique()
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>印刷用 予想一覧</title>
<style>
  * {{ box-sizing:border-box; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
  .nw {{ white-space:nowrap; }}
  body {{ margin:0; background:#F6F1E4; color:#2A2118; font-family:"Noto Sans JP","Hiragino Sans",system-ui,sans-serif; font-size:13px; }}
  header {{ background:#1F4D3A; color:#fff; padding:14px 16px; }} header h1 {{ margin:0; font-size:1.2rem; }}
  header p {{ margin:4px 0 0; font-size:.8rem; opacity:.9; }} header a {{ color:#F0D896; }}
  main {{ max-width:1000px; margin:0 auto; padding:12px; }}
  /* 操作パネル */
  .pp-controls {{ background:#fff; border:1px solid #E4DAC0; border-radius:10px; padding:12px; margin-bottom:12px; }}
  .pp-controls h3 {{ margin:0 0 8px; font-size:1rem; }}
  .pp-quick {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .pp-quick button, .mini {{ border:1px solid #1F4D3A; background:#fff; color:#1F4D3A; border-radius:999px; padding:5px 12px; font-size:12px; font-weight:700; cursor:pointer; }}
  .pp-quick button:active, .mini:active {{ background:#1F4D3A; color:#fff; }}
  .mini {{ padding:2px 9px; font-size:11px; margin-left:6px; }}
  .pp-vrow {{ border-top:1px solid #EEE6D2; padding:8px 0; }}
  .pp-vname {{ font-weight:700; margin-bottom:6px; }}
  .pp-chips {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(78px,1fr)); gap:6px; }}
  .rc-chip input {{ position:absolute; opacity:0; pointer-events:none; }}
  .rc-chip span {{ display:flex; flex-direction:column; align-items:center; border:2px solid #D8CDB2; border-radius:8px; padding:4px 2px; background:#F3EEE2; color:#8A7E6A; cursor:pointer; line-height:1.25; }}
  .rc-chip .cn {{ font-size:10.5px; font-weight:700; color:#1F4D3A; white-space:nowrap; overflow:hidden; max-width:100%; }}
  .rc-chip b {{ font-size:14px; }} .rc-chip small {{ font-size:10px; }} .rc-chip em {{ font-style:normal; font-size:11px; font-weight:700; }} .rc-chip .hc {{ font-style:normal; font-size:11px; font-weight:700; color:#2A2118; }}
  .rc-chip span {{ position:relative; }}
  .rc-chip input:checked + span {{ background:#1F4D3A; border-color:#1F4D3A; color:#fff; }}
  .rc-chip input:checked + span .cn, .rc-chip input:checked + span .hc {{ color:#fff; }}
  .rc-chip input:checked + span::after {{ content:"✓"; position:absolute; top:1px; right:4px; font-size:11px; font-weight:700; color:#fff; }}
  .rc-chip.hi input:checked + span em {{ color:#FFB3A7; }} .rc-chip.lo input:checked + span em {{ color:#A8E6C0; }}
  .pp-none {{ padding:24px; text-align:center; color:#8A7E6A; }}
  .rc-chip.hi em {{ color:#C0392B; }} .rc-chip.lo em {{ color:#2E7D4F; }}
  .pp-row {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin:10px 0 0; }}
  .pp-print {{ background:#1F4D3A; color:#fff; border:0; border-radius:8px; padding:10px 18px; font-size:15px; font-weight:700; }}
  .pp-print2 {{ background:#fff; color:#1F4D3A; border:1.5px solid #1F4D3A; border-radius:8px; padding:9px 14px; font-size:13px; font-weight:700; }}
  .pp-print:disabled, .pp-print2:disabled {{ opacity:.45; }}
  .pp-made {{ margin:8px 0 2px; font-size:14px; }}
  .pp-made a.pp-open {{ display:inline-block; background:#C8102E; color:#fff; border-radius:8px; padding:10px 18px; font-weight:700; text-decoration:none; }}
  .pp-count {{ font-weight:700; }}
  .pp-hint {{ font-size:11px; color:#6B5F4D; margin:8px 0 0; line-height:1.6; }}
  /* レースカード */
  .pp-venue h2 {{ font-size:1rem; margin:14px 0 6px; }}
  .pp-card {{ background:#fff; border:1px solid #bbb; border-radius:6px; padding:10px 12px; margin:0 0 12px; break-inside:avoid; }}
  .pp-head {{ display:flex; gap:12px; align-items:baseline; border-bottom:3px solid #1F4D3A; padding-bottom:4px; }}
  .rno {{ font-size:1rem; font-weight:700; }} .rno b {{ font-size:1.6rem; }} .rname {{ font-size:1.25rem; font-weight:800; }}
  .pp-post {{ margin-left:auto; }} .pp-post b {{ font-size:1.25rem; }}
  .pp-cond {{ margin:6px 0; display:flex; flex-wrap:wrap; gap:4px; }}
  .ub.bfav {{ background:#D9EEDF !important; box-shadow:inset 0 0 0 2px #6FAE85; }} .ub.bunf {{ color:#B0A796; }}
  .tag.bias-in {{ background:#D9EEDF; border-color:#6FAE85; }} .tag.bias-out {{ background:#F6E3D3; border-color:#D9A27A; }}
  .tag {{ background:#EEF3EF; border:1px solid #C9D9CF; border-radius:4px; padding:1px 7px; font-size:11.5px; }}
  .pp-sum {{ display:grid; grid-template-columns:1fr 1.3fr 2.2fr; gap:6px; margin:6px 0; }}
  .box {{ border:1px solid #DDD3BC; border-radius:6px; padding:4px 8px; background:#FCFAF4; }}
  .box i {{ display:block; font-style:normal; font-size:10.5px; color:#6B5F4D; }}
  .box b {{ font-size:1.3rem; }} .box small {{ display:block; font-size:10.5px; color:#555; }}
  .box.man.hi {{ background:#FDECEA; border-color:#E6A39B; }} .box.man.hi b {{ color:#C0392B; }}
  .box.man.lo b {{ color:#2E7D4F; }}
  .ai3 {{ display:flex; flex-wrap:wrap; align-items:baseline; column-gap:14px; }} .ai3 i {{ flex-basis:100%; }}
  .ai3 .t3 {{ display:flex; gap:4px; align-items:baseline; line-height:1.5; }} .t3 > b {{ font-size:1.05rem; }} .t3n {{ font-weight:700; }} .t3p {{ color:#555; font-variant-numeric:tabular-nums; }}
  .pp-bet {{ margin:6px 0; padding:5px 8px; border:2px solid #B8862B; border-radius:6px; background:#FBF6E8; }}
  .cb {{ display:inline-block; border:1px solid #999; border-radius:3px; padding:0 4px; margin:1px 2px; background:#fff; font-variant-numeric:tabular-nums; }}
  /* 出走表(競馬新聞の形: 1頭1行、右に近4走) */
  main {{ max-width:1400px; }}
  .pp-card {{ overflow-x:auto; }}
  .pp-t {{ width:100%; min-width:1180px; border-collapse:collapse; margin-top:6px; font-variant-numeric:tabular-nums; table-layout:fixed; }}
  .pp-t th {{ background:#1F4D3A; color:#fff; font-size:10.5px; font-weight:700; padding:3px; border:1px solid #1F4D3A; line-height:1.25; }}
  .pp-t td {{ border:1px solid #cfc8b8; padding:2px 4px; vertical-align:middle; line-height:1.3; }}
  .pp-t tr.odd td {{ background:#F7F5EF; }} .pp-t tr.top td {{ background:#FFF1D6; }}
  .pp-t .sep {{ border-left:2px solid #777; }}
  col.c-mk {{ width:26px; }} col.c-wk {{ width:28px; }} col.c-ub {{ width:30px; }} col.c-h {{ width:190px; }} col.c-od {{ width:52px; }}
  col.c-ai {{ width:118px; }} col.c-st {{ width:178px; }} col.c-memo {{ width:70px; }}
  .c {{ text-align:center; }} .r {{ text-align:right; }} .b {{ font-weight:700; }} .sm {{ font-size:10.5px; }}
  .nm {{ font-weight:700; font-size:14px; white-space:nowrap; overflow:hidden; }}
  .hs {{ font-size:10.5px; white-space:nowrap; overflow:hidden; color:#333; }}
  .ub {{ font-weight:700; font-size:16px; }}
  .mk {{ text-align:center; font-weight:900; font-size:17px; }} .mk-◎ {{ color:#C0392B; }} .mk-○ {{ color:#1F4D3A; }} .mk-▲ {{ color:#2a6ad1; }}
  .wk {{ display:inline-block; width:20px; text-align:center; border:1px solid #888; border-radius:3px; font-weight:700; }}
  .od .popn {{ font-size:15px; font-weight:700; }} .od .popn small {{ font-size:9px; font-weight:400; }} .pp1 {{ color:#C0392B; font-weight:700; }}
  .ai div {{ white-space:nowrap; overflow:hidden; }} .ai b {{ font-size:14px; }} .ai small {{ font-size:9px; }}
  .bar {{ display:inline-block; vertical-align:middle; width:28px; height:5px; background:#eee; border-radius:2px; }}
  .bar span {{ display:block; height:100%; background:#C0392B; border-radius:2px; }}
  .evh {{ color:#C0392B; font-weight:700; }}
  .vt {{ font-size:10px; white-space:nowrap; padding:0 4px; border-radius:3px; }}
  .v-hot {{ background:#C0392B; color:#fff; font-weight:700; }} .v-ok {{ background:#FCE3C4; color:#7A4A00; }} .v-bad {{ color:#999; }}
  .bl {{ font-size:9.5px; color:#5a4a2a; white-space:nowrap; overflow:hidden; }} .plc {{ font-size:9.5px; color:#555; }}
  .pp-pop {{ font-size:11px; margin:2px 0 4px; padding:2px 8px; background:#F3F7F4; border:1px solid #C9D9CF; border-radius:6px; }} .pp-pop i {{ font-style:normal; color:#6B5F4D; margin-right:6px; }} .pp-pop span {{ color:#C0392B; font-weight:700; }}
  .stat {{ font-size:10px; white-space:nowrap; overflow:hidden; }} .stat b {{ font-weight:700; }} .hl {{ color:#C0392B; }}
  .run {{ font-size:9.5px; padding:2px 3px; }} .run.none {{ background:#f2f2f2 !important; }}  /* 斜線(repeating-linear-gradient)はPDFが巨大になる(1枠ごとにページ大の模様)ので無地 */
  .rw {{ display:flex; gap:4px; align-items:center; }}
  .fin {{ flex:0 0 auto; min-width:22px; text-align:center; font-size:15px; font-weight:900; border-radius:4px; padding:1px 2px; color:#555; }}
  .fin.f1 {{ background:#C0392B; color:#fff; }} .fin.f23 {{ background:#F6D6D2; color:#B03024; }} .fin.f45 {{ color:#222; }}
  .rl {{ display:flex; flex-direction:column; min-width:0; }} .rl > span {{ white-space:nowrap; overflow:hidden; }}
  .rl b {{ font-weight:700; }} .dw {{ color:#C0392B; font-weight:700; }} .l3top {{ color:#C0392B; font-weight:700; }}
  .memo {{ border-left:2px solid #777 !important; }}
  .pp-grid.two {{ display:grid; grid-template-columns:1fr; }}
  .pp-dl {{ margin:8px 0; font-size:13px; }} .pp-dl b {{ margin-right:6px; }}
  .pp-dl a {{ display:inline-block; margin:3px 4px 3px 0; padding:5px 10px; border-radius:999px; background:#1F4D3A; color:#fff; text-decoration:none; font-weight:700; font-size:12px; }}
  .pp-dl a.sub {{ background:#fff; color:#1F4D3A; box-shadow:inset 0 0 0 1.5px #1F4D3A; }}
  /* 2レースで1枚: 近3走(2行ずつ)・成績・血統・複%/込% まで出す。4走前・メモ・人気の組・買い目は省く */
  .ptag {{ display:block; font-size:7px; font-weight:800; line-height:1.1; margin-top:1px; border:1px solid #333; border-radius:2px; padding:0 1px; white-space:nowrap; }}
  .ptag.tg-go {{ background:#C8102E; color:#fff; border-color:#C8102E; }} .ptag.tg-ng {{ background:#222; color:#fff; }}
  .ptag.tg-ok {{ color:#1F4D3A; border-color:#9bb8a6; }} .ptag.tg-warn {{ background:#FFF0C2; }}
  .ptag.tg-push {{ background:#2E5BA8; color:#fff; border-color:#2E5BA8; }}
  body.compact .pp-t td:nth-child(11), body.compact .pp-t td:nth-child(12),
  body.compact .pp-t th:nth-child(11), body.compact .pp-t th:nth-child(12),
  body.compact .pp-t col:nth-child(n+11), body.compact .pp-pop:not(.pp-hit), body.compact .pp-bet {{ display:none; }}
  body.compact .pp-t {{ min-width:0; }} body.compact col.c-h {{ width:150px; }} body.compact col.c-ai {{ width:70px; }} body.compact col.c-od {{ width:44px; }}
  body.compact .od {{ white-space:nowrap; }}
  body.compact .hs:nth-of-type(n+2), body.compact .plc, body.compact .rl > span:nth-child(3), body.compact .stat .stc {{ display:none; }}
  body.compact .nm {{ display:inline; }} body.compact .horse .hs {{ display:inline; margin-left:3px; }}
  body.compact td.horse {{ white-space:nowrap; overflow:hidden; max-width:150px; }} body.compact td.horse .bl {{ overflow:hidden; text-overflow:clip; }}
  body.compact .od .popn {{ font-size:9px; line-height:1; }} body.compact .od .b {{ font-size:7.5px; line-height:1; }}
  body.compact .od .popn small {{ display:none; }}
  body.compact .ai .vt {{ display:none; }} body.compact .fin {{ font-size:11px !important; min-width:15px; padding:0 1px; }}
  body.compact .stat {{ line-height:1.15; }}
  @media (max-width:640px) {{ .pp-sum {{ grid-template-columns:1fr 1fr; }} .ai3 {{ grid-column:1/-1; }} }}
  @media print {{
    @page {{ size:A4 landscape; margin:6mm; }}
    body {{ background:#fff; font-size:10px; }} header, .pp-controls {{ display:none; }} main {{ padding:0; max-width:none; }}
    .pp-card {{ overflow:visible; }} .pp-t {{ min-width:0; }}
    .pp-card.off {{ display:none !important; }} .pp-none {{ display:none !important; }}
    .pp-venue {{ break-before:page; }} .pp-venue:first-of-type {{ break-before:auto; }}
    .pp-venue:has(.pp-grid:not(.two)) > h2 {{ display:none; }}
    .pp-grid:not(.two) .pp-card {{ break-after:page; break-inside:auto; padding:0; margin:0; border:0; }}
    .pp-t td {{ padding:1px 3px; line-height:1.22; }} .pp-t th {{ font-size:9px; padding:1px 2px; }}
    .run {{ font-size:8.6px; }} .fin {{ font-size:13px; min-width:19px; }} .nm {{ font-size:12.5px; }} .hs, .stat {{ font-size:9px; }}
    .ub {{ font-size:14px; }} .mk {{ font-size:15px; }} .od .popn {{ font-size:13px; }} .ai b {{ font-size:12.5px; }}
    .pp-t tr {{ break-inside:avoid; }} .pp-sum {{ margin:3px 0; }} .box {{ padding:1px 6px; }} .box b {{ font-size:1.05rem; }}
    .pp-head {{ padding-bottom:2px; }} .rno b {{ font-size:1.35rem; }} .pp-cond {{ margin:2px 0; }} .tag {{ font-size:9.5px; padding:0 5px; }}
    .pp-sum {{ grid-template-columns:0.8fr 1.6fr 3fr; }} .box i {{ display:inline; margin-right:6px; }} .box small {{ display:inline; margin-left:6px; }} .ai3 i {{ flex-basis:auto; }}
    .pp-t td {{ line-height:1.15; }} .bl, .plc {{ font-size:8px; }} .pp-pop {{ font-size:9px; padding:1px 6px; margin:1px 0 2px; }}
    .pp-card.big .pp-t td {{ padding:0 2px; line-height:1.07; }} .pp-card.big .run {{ font-size:8px; }} .pp-card.big .nm {{ font-size:11px; }}
    .pp-card.big .fin {{ font-size:12px; }}
    .pp-card.huge .pp-t td {{ line-height:1.0; }} .pp-card.huge .run {{ font-size:7.6px; }} .pp-card.huge .hs, .pp-card.huge .bl, .pp-card.huge .stat, .pp-card.huge .plc {{ font-size:7.4px; }}
    body.compact .pp-grid .pp-card {{ break-after:auto !important; break-inside:avoid; margin:0 0 3mm; padding:0; border:0; border-bottom:1px dashed #999 !important; }}
    body.compact .pp-venue {{ break-before:auto; }} body.compact .pp-venue > h2 {{ display:none; }}
    body.compact .pp-t td {{ padding:0 2px; line-height:1.0; }} body.compact .run {{ font-size:6.6px; }} body.compact .nm {{ font-size:9px; }}
    body.compact .hs, body.compact .stat, body.compact .plc, body.compact .bl, body.compact .ai .sm {{ font-size:6.4px; }}
    body.compact .fin {{ font-size:9px !important; }} body.compact .pp-sum {{ margin:1px 0; }}
    body.compact .pp-cond, body.compact .pp-sum {{ font-size:8.5px; }} body.compact .rname {{ font-size:1rem; }}
    .pp-card.huge .nm {{ font-size:10.5px; }} .pp-card.huge .pp-sum {{ margin:1px 0; }} .pp-card.huge .box b {{ font-size:.95rem; }} .pp-card.big .pp-sum {{ margin:2px 0; }} .pp-card.big .pp-cond {{ margin:1px 0; }} .nm {{ font-size:11.5px; }} .hs, .stat {{ font-size:8.5px; }} .run {{ font-size:8.3px; }}
  }}
</style></head><body>
<header><h1>印刷用 予想一覧</h1>
<p>{_html.escape(date_label)} ・ 更新 {_html.escape(generated_at)} ・ <a href="index.html">全レースの予想</a> ・ <a href="picks.html">買うべきレース</a></p></header>
<main>
  <div class="pp-controls">
    <h3>印刷するレースを選ぶ(全{n}レース)</h3>
    <div class="pp-quick">
      <button type="button" data-q="all">全部</button><button type="button" data-q="none">全部外す</button>
      <button type="button" data-q="bet">AI買い目のレース</button><button type="button" data-q="are">荒れそう(万馬券率50%以上)</button>
      <button type="button" data-q="future">発走前のレース</button>
    </div>
    {picker}
    <div class="pp-dl" id="ppPdf"></div>
    <div class="pp-row">
      <label>レイアウト <select id="ppLay"><option value="1">1枚1レース(全部入り・A4横)</option><option value="2">2レースで1枚(近2走まで・A4縦)</option></select></label>
      <span class="pp-count" id="ppCount"></span>
      <button type="button" class="pp-print" id="ppPrint">選んだレースをPDFにする</button>
      <button type="button" class="pp-print2" id="ppPrintBr">ブラウザで印刷</button>
    </div>
    <div class="pp-made" id="ppMade"></div>
    <p class="pp-hint">レース番号をタップで選ぶ(緑になって✓が付く。もう一度タップで外す)(下の数字は3連複の万馬券率。赤=荒れそう・緑=堅そう)。選んだレースだけ下に表示・印刷されます。
    「選んだレースをPDFにする」→「できたPDFを開く」で、選んだレースだけのPDFが開きます(スマホ・LINEなどのアプリ内でも使えます。そこから印刷・保存)。
    「ブラウザで印刷」はパソコン向け(印刷画面で「PDFとして保存」も可)。<br>
    紙はA4横。表の見方: 印=1着率の順(サイトと同じ)、1着%(赤い棒)=サイトと同じオッズ込みの1着率、AIだけ%=オッズを入れる前のAIの1着率、複勝%=3着内率(サイトと同じ)、期待値=AI1着率×単勝(1以上は赤)、妙味=AIと人気のズレ、
    成績=通算・同距離帯の3着内率(50%以上は赤)・間隔・騎手/厩舎の勝率。<br>
    上り=過去3走で一番速かった上がり3Fが、そのコースの標準より何秒速いか(赤=このレースの上位3頭)、着差=前走と近3走で一番良かった勝ち馬との差(秒。勝=1着、0.2以内は赤)、
    コース傾向=このコースの枠(内1-2枠・中・外7-8枠)と脚質ごとの3着内率(赤=一番高い)、当日バイアス=その日の同じ芝ダの終わったレースで来た馬番の内外(緑の馬番=有利な側・灰=不利な側)、
    狙い目！/普通/注意/危険！=◎・旧◎の一言(旧◎が◎と違う人気薄=狙い目、1〜3番人気=普通、◎が4〜5番人気=注意、◎と旧◎が同じ人気薄=危険、危険のレースの代わり=推し(込%1位))、
    指数=スピード指数(過去3走の最高。走破タイムを同じ競馬場・芝ダ・距離・馬場の勝ちタイムの基準と比べたもの。50≒勝ち馬並み、赤=このレースの上位3頭。かっこ内は前走)、
    近4走: 左の大きい数字=着順(1着は赤地・2〜3着はピンク)、1行目=日付 場 クラス 距離馬場、2行目=頭数・馬番・人気(1人気は赤)・騎手斤量、
    3行目=タイム(勝ち馬との差、勝った時は2着との差を赤で)・上り3F(①〜③=メンバー中の順位)・通過順・馬体重。メモ欄は手書き用です。</p>
  </div>
  <p class="pp-none" id="ppNone">上のレース番号をタップして、印刷するレースを選んでください(「全部」で全レース)。</p>
  {sections or '<p>本日の予想はありません。</p>'}
</main>
<script>
(function(){{
  var KEY='jra-print-sel-'+{json.dumps(date_label)};
  function hm(){{ var d=new Date(); return ('0'+d.getHours()).slice(-2)+':'+('0'+d.getMinutes()).slice(-2); }}
  var boxes=Array.prototype.slice.call(document.querySelectorAll('.pp-r'));
  function card(id){{ return document.getElementById('c'+id); }}
  function save(){{ try{{ localStorage.setItem(KEY, JSON.stringify(boxes.filter(function(b){{return b.checked;}}).map(function(b){{return b.value;}}))); }}catch(e){{}} }}
  var PS=document.createElement('style'); document.head.appendChild(PS);
  function apply(){{
    var two=document.getElementById('ppLay').value==='2', n=0;
    document.body.classList.toggle('compact',two);
    PS.textContent = two ? '@page {{ size:A4 portrait; margin:6mm; }}' : '@page {{ size:A4 landscape; margin:6mm; }}';
    boxes.forEach(function(b){{ var c=card(b.value); if(!c) return; c.style.display=b.checked?'':'none'; c.classList.toggle('off',!b.checked); if(b.checked) n++; }});
    document.querySelectorAll('.pp-venue').forEach(function(v){{
      var any=Array.prototype.some.call(v.querySelectorAll('.pp-card'),function(c){{ return c.style.display!=='none'; }});
      v.style.display=any?'':'none';
    }});
    document.getElementById('ppCount').textContent=n ? n+'レース選択中' : 'レースを選んでください';
    var nn=document.getElementById('ppNone'); if(nn) nn.style.display=n?'none':'';
    document.getElementById('ppPrint').disabled=(n===0); document.getElementById('ppPrintBr').disabled=(n===0);
    save();
  }}
  // 最初は何も選ばない。タップしたレースが選ばれる(選んだレースはブラウザに覚えておく)
  try{{ var on=JSON.parse(localStorage.getItem(KEY)||'[]'); boxes.forEach(function(b){{ b.checked = on.indexOf(b.value)>=0; }}); }}catch(e){{}}
  // URLで指定(できあがりPDFを作るとき用): ?sel=all|bet|are|v:競馬場 &lay=2
  var qs=new URLSearchParams(location.search), sel=qs.get('sel');
  if(qs.get('lay')) document.getElementById('ppLay').value=qs.get('lay');
  if(sel){{ boxes.forEach(function(b){{ var c=card(b.value); if(!c) return; var f=' '+(c.dataset.flags||'')+' ';
    b.checked = sel==='all' ? true : sel.indexOf('v:')===0 ? c.dataset.venue===sel.slice(2) : sel.indexOf('id:')===0 ? b.value===sel.slice(3) : f.indexOf(' '+sel+' ')>=0; }}); KEY=KEY+'-url'; }}
  // できあがりPDF(GitHubで作った物)のリンク
  var PDFIDX=null;
  fetch('pdf/index.json?t='+Date.now()).then(function(r){{ return r.ok?r.json():null; }}).then(function(j){{
    PDFIDX=j;
    if(!j||!j.files||!j.files.length) return;
    document.getElementById('ppPdf').innerHTML='<b>できあがりPDF</b><small>('+j.made+' 作成)</small><br>'+j.files.map(function(f,i){{
      return '<a class="'+(i>1?'sub':'')+'" href="pdf/'+encodeURIComponent(f.file)+'?t='+Date.now()+'" download>'+f.label+'('+f.pages+'枚)</a>'; }}).join('');
  }}).catch(function(){{}});
  document.querySelectorAll('.pp-quick button').forEach(function(btn){{ btn.addEventListener('click',function(){{
    var q=btn.dataset.q, now=hm();
    boxes.forEach(function(b){{ var c=card(b.value); if(!c) return; var f=' '+(c.dataset.flags||'')+' ';
      b.checked = q==='all' ? true : q==='none' ? false : q==='future' ? !(c.dataset.post && c.dataset.post<now) : f.indexOf(' '+q+' ')>=0; }});
    apply();
  }}); }});
  document.querySelectorAll('.pp-vrow .mini').forEach(function(btn){{ btn.addEventListener('click',function(){{
    var row=btn.closest('.pp-vrow'), on=btn.dataset.act==='von';
    row.querySelectorAll('.pp-r').forEach(function(b){{ b.checked=on; }}); apply();
  }}); }});
  boxes.forEach(function(b){{ b.addEventListener('change',apply); }});
  document.getElementById('ppLay').addEventListener('change',apply);
  // 「選んだレースをPDFにする」: GitHubで作ったレースごとのPDF(pdf/r/)をスマホ側でつなげて1つのPDFにする。
  // スマホやアプリ内ブラウザでは window.print() が動かないことが多いため(11/14)。
  var made=document.getElementById('ppMade');
  function loadLib(){{ return window.PDFLib ? Promise.resolve() : new Promise(function(ok,ng){{ var s=document.createElement('script');
    s.src='pdf-lib.min.js'; s.onload=ok; s.onerror=ng; document.head.appendChild(s); }}); }}
  document.getElementById('ppPrint').addEventListener('click',function(){{
    apply();
    var ids=boxes.filter(function(b){{return b.checked;}}).map(function(b){{return b.value;}});
    var lay=document.getElementById('ppLay').value, btn=this;
    if(!PDFIDX||!PDFIDX.per_race){{ made.innerHTML='レースごとのPDFがまだできていません。上の「できあがりPDF」か「ブラウザで印刷」を使ってください。'; return; }}
    btn.disabled=true; made.textContent='PDFを作っています…('+ids.length+'レース)';
    loadLib().then(function(){{
      return Promise.all(ids.map(function(id){{ return fetch('pdf/r/'+id+'_'+lay+'.pdf?t='+PDFIDX.ts).then(function(r){{ return r.ok?r.arrayBuffer():null; }}); }}));
    }}).then(function(bufs){{
      var L=window.PDFLib; return L.PDFDocument.create().then(function(out){{
        var srcs=bufs.filter(Boolean), miss=bufs.length-srcs.length;
        return Promise.all(srcs.map(function(b){{ return L.PDFDocument.load(b); }})).then(function(docs){{
          if(lay==='1'){{
            return docs.reduce(function(p,d){{ return p.then(function(){{ return out.copyPages(d,d.getPageIndices()).then(function(ps){{ ps.forEach(function(pg){{ out.addPage(pg); }}); }}); }}); }},Promise.resolve()).then(function(){{ return [out,miss]; }});
          }}
          // 2レースで1枚: A5横のページを2つずつA4縦に上下に並べる
          var pages=[]; docs.forEach(function(d){{ d.getPages().forEach(function(pg){{ pages.push(pg); }}); }});
          return pages.reduce(function(p,pg){{ return p.then(function(a){{ return out.embedPage(pg).then(function(e){{ a.push(e); return a; }}); }}); }},Promise.resolve([])).then(function(emb){{
            var W=595.28,H=841.89;
            for(var i=0;i<emb.length;i+=2){{ var pg=out.addPage([W,H]);
              [emb[i],emb[i+1]].forEach(function(e,k){{ if(!e) return; var sc=Math.min(W/e.width,(H/2)/e.height);
                pg.drawPage(e,{{x:(W-e.width*sc)/2,y:H-(k+1)*(H/2)+((H/2)-e.height*sc)/2,width:e.width*sc,height:e.height*sc}}); }}); }}
            return [out,miss];
          }});
        }});
      }});
    }}).then(function(r){{
      return r[0].save().then(function(bytes){{
        var url=URL.createObjectURL(new Blob([bytes],{{type:'application/pdf'}})), n=r[0].getPageCount();
        made.innerHTML='<a class="pp-open" href="'+url+'" target="_blank" download="keiba_{date_label}.pdf">できたPDFを開く('+n+'枚)</a>'+
          '<small> '+PDFIDX.made+'時点のオッズ'+(r[1]?'・'+r[1]+'レースはまだPDFがありません':'')+'</small>';
      }});
    }}).catch(function(e){{ made.textContent='PDFを作れませんでした('+e+')。上の「できあがりPDF」を使ってください。'; }})
      .then(function(){{ btn.disabled=false; }});
  }});
  document.getElementById('ppPrintBr').addEventListener('click',function(){{ apply(); window.print(); }});
  apply();
}})();
</script>
</body></html>"""
