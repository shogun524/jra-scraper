"""
オッズだけを取り直して予測ファイルを更新する(定期実行用)

旧AI(LightGBM)は動かさない。オッズと、オッズから計算する項目(期待値・人気順位・人気との乖離・妙味)を最新化し、
オッズのそろったレースは 1着率・3連対率・印 をオッズ+補正モデル(market_model.py)で作り直す。
ブラウザを使わないので1回数十秒で終わり、10分おきの定期実行に向いている。

使い方:
  python src/update_odds.py site/predictions.csv
  python src/update_odds.py site/predictions.csv --only-upcoming   # 発走前のレースだけ更新

発走済みのレースは、確定後にAPIがオッズを返さなくなる(data が空)ことがある。
その場合は既存のオッズを消さずに残す(最後に取れた値=ほぼ最終オッズが残る)。
"""
import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from fetch_odds import LAST_STATUS, fetch_odds_http, fetch_win_place_http, fetch_win_place_yahoo  # noqa: F401
import market_model  # noqa: E402

JST = timezone(timedelta(hours=9))


def _value_tag(ev):
    """predict.py と同じ閾値で妙味を判定する。"""
    if pd.isna(ev):
        return ""
    if ev >= 1.3:
        return "妙味大"
    if ev >= 1.0:
        return "妙味あり"
    if ev >= 0.75:
        return "妥当"
    return "過剰人気"


def recompute_odds_columns(df: pd.DataFrame) -> pd.DataFrame:
    """オッズから導出する列を predict.py と同じ式で計算し直す。
    オッズがそろったレースは、1着率・3連対率・印もオッズ+補正モデル(market_model.py)で作り直す。"""
    df["odds_win"] = pd.to_numeric(df["odds_win"], errors="coerce")
    df = market_model.apply(df)
    df["market_rank"] = df.groupby("race_id")["odds_win"].rank(ascending=True, method="min")
    df["rank_diff"] = df["market_rank"] - df["pred_win_rank"]
    df.loc[df["odds_win"].isna(), ["market_rank", "rank_diff"]] = np.nan
    df["expected_value"] = (df["pred_win_norm"] * df["odds_win"]).round(2)
    if "mm_win" in df.columns:   # 期待値はオッズ込みの1着率(込%)×オッズ(AIの1着率は強気すぎて期待値が高く出すぎるため)
        mmv = pd.to_numeric(df["mm_win"], errors="coerce")
        df["expected_value"] = (mmv * df["odds_win"]).round(2).where(mmv.notna(), df["expected_value"])
    ev_tag = df["expected_value"].apply(_value_tag)
    if "value_ratio" in df.columns:   # オッズ+補正モデルのレースは「オッズの見込みの何倍か」で判定
        df["value_tag"] = df["value_ratio"].map(market_model._value_tag).where(df["value_ratio"].notna(), ev_tag)
    else:
        df["value_tag"] = ev_tag
    return df


def _is_upcoming(post_time, now: datetime, grace_min: int = 10) -> bool:
    """発走時刻(例 '15:45')が、今より grace_min 分前以降ならTrue。不明なら更新対象にする。"""
    if not isinstance(post_time, str) or ":" not in post_time:
        return True
    try:
        h, m = map(int, post_time.split(":")[:2])
    except ValueError:
        return True
    post = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return post >= now - timedelta(minutes=grace_min)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="更新する predictions.csv")
    ap.add_argument("--only-upcoming", action="store_true",
                    help="発走前(と発走直後10分以内)のレースだけ更新する")
    ap.add_argument("--sleep", type=float, default=0.8,
                    help="レース間の待機秒数(アクセス負荷を抑えるため)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"{args.csv} がありません。予測がまだ一度も作られていないため終了します。")
        return 2

    df = pd.read_csv(args.csv)
    if df.empty:
        print("予測ファイルが空です。終了します。")
        return 2
    if "odds_win" not in df.columns:
        df["odds_win"] = np.nan

    now = datetime.now(JST)
    today = now.strftime("%Y-%m-%d")
    tomorrow = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    race_day = str(df["race_date"].iloc[0])[:10] if "race_date" in df.columns else today
    # 今日のレースに加えて、翌日のレース(前日発売のオッズ)も取る
    if race_day not in (today, tomorrow):
        print(f"予測ファイルは {race_day} のもので、今日({today})・明日ではありません。終了します。")
        return 2
    ahead = race_day == tomorrow

    race_ids = list(dict.fromkeys(df["race_id"].astype(str)))
    if args.only_upcoming and "post_time" in df.columns and not ahead:
        pt = df.groupby(df["race_id"].astype(str))["post_time"].first()
        race_ids = [r for r in race_ids if _is_upcoming(pt.get(r), now)]

    print(f"{now:%H:%M} オッズ更新: 対象 {len(race_ids)} レース")
    if not race_ids:
        # 全レースが発走済み(夕方以降など)。ページを作り直しても中身は変わらないので、
        # 無駄なデプロイをしないよう「更新対象なし」で終わる。
        print("発走前のレースがないため、更新するものはありません。")
        return 2
    updated_races = 0
    yoso = {}
    for rid in race_ids:
        # 12/13: Yahoo(スポナビ)を先に使う。netkeiba は発表より遅れてズレることがある。Yahooで取れなければ netkeiba
        odds, place, yst = fetch_win_place_yahoo(rid)
        if odds and len(odds) >= 2:
            st = "real"
        else:
            odds, place = fetch_win_place_http(rid)
            st = LAST_STATUS.get(rid, "")
        if odds:
            mask = df["race_id"].astype(str) == rid
            # 12/12: 発売前は netkeiba の予想オッズ(status=yoso)が返る。どちらかを覚えておく(ページに「予想オッズ」と出す・あとで当たり具合を確かめる)
            if "odds_src" not in df.columns:
                df["odds_src"] = ""
            df.loc[mask, "odds_src"] = "yoso" if st == "yoso" else "real"
            if st == "yoso":
                yoso[rid] = {"ts": now.strftime("%Y-%m-%d %H:%M"), "odds": {str(k): v for k, v in odds.items()}}
            new = df.loc[mask, "umaban"].map(lambda u: odds.get(int(u)) if pd.notna(u) else None)
            # 取れた馬だけ上書きし、取れなかった馬は既存値を残す
            df.loc[mask, "odds_win"] = new.where(new.notna(), df.loc[mask, "odds_win"])
            if place:  # 複勝(下限・上限)。新聞・サイトでアプリを開かなくても見られるように
                for col, idx in (("odds_place_lo", 0), ("odds_place_hi", 1)):
                    if col not in df.columns:
                        df[col] = np.nan
                    pv = df.loc[mask, "umaban"].map(lambda u, i=idx: place.get(int(u), (None, None))[i] if pd.notna(u) else None)
                    df.loc[mask, col] = pd.to_numeric(pv, errors="coerce").where(pv.notna(), df.loc[mask, col])
            updated_races += 1
            print(f"  [{rid}] {int(rid[-2:])}R {len(odds)}頭分を更新")
        time.sleep(args.sleep)

    df = recompute_odds_columns(df)
    try:   # 1/2: 予測精度モデルの1着率と単勝の狙い(確定オッズを予想して期待値を出す。acc_model.py)
        import acc_model
        df = acc_model.apply(df, os.path.join(os.path.dirname(os.path.abspath(args.csv)), "acc_feats.csv"))
        print(f"単勝の狙い {int((df['acc_nerai'] == 1).sum())}頭")
        # 記録: 発走前のレースは、その時点の狙いを history/nerai_<日付>.csv に上書きで残す(発走前の最後の値が残る。あとで結果と突き合わせる)
        _up = set(race_ids)
        rec = df[df["race_id"].astype(str).isin(_up) & df["acc_ev"].notna()][["race_id", "umaban", "odds_win", "acc_odds_pred", "acc_win", "acc_ev", "acc_nerai"]].copy()
        if len(rec):
            rec["ts"] = now.strftime("%Y-%m-%d %H:%M")
            hp = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "history", f"nerai_{race_day}.csv")
            os.makedirs(os.path.dirname(hp), exist_ok=True)
            if os.path.exists(hp):
                old = pd.read_csv(hp, dtype={"race_id": str})
                rec = pd.concat([old[~old["race_id"].astype(str).isin(set(rec["race_id"].astype(str)))], rec])
            rec.to_csv(hp, index=False)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] acc_model: {e}")
    df.to_csv(args.csv, index=False)
    if yoso:   # 予想オッズの記録(本物のオッズが出る前の最後の値が残る)。あとで「予想オッズ・AI・本物のオッズ」の当たり具合を比べる
        import json as _json
        yp = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "odds_history", f"yoso_{race_day}.json")
        try:
            old = _json.load(open(yp, encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        old.update(yoso)
        os.makedirs(os.path.dirname(yp), exist_ok=True)
        _json.dump(old, open(yp, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"予想オッズ {len(yoso)}レース分を {yp} に記録")
    print(f"完了: {updated_races}/{len(race_ids)} レースのオッズを更新しました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
