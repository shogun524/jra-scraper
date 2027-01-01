"""
JRA競馬AI - 予測(ランキング出力)
新しい出馬表(まだ結果の出ていないレース)を入力し、馬ごとの1着率・3連対率を予測してランキング化する。

【重要な前提】
このスクリプトは data/race_result.csv に入っている過去実績を使って
「その馬・その騎手・その調教師・その枠のこれまでの成績」を計算する。
このCSVは2021-07-31までしか実績が入っていないため、2021-08以降の直近成績は反映されない。
毎週自動で"今の"精度を保つには、直近レース結果を継続的に追加していく仕組み(スクレイパー)が別途必要。
( .github/workflows/weekly_predict.yml の TODO 参照 )

入力CSVの想定カラム(出馬表の時点でわかる情報のみ):
  race_id, race_date, track_code, surface, distance, baba, weather,
  waku, umaban, horse, sex, age, weight_carry, jockey, trainer,
  horse_weight(任意), odds_win(任意, 直前オッズがあれば期待値も計算)
"""
import sys
import os
import json
import duckdb
import lightgbm as lgb
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrape_race_result import JOCKEY_KEY_SQL, jockey_key, normalize_trainer, race_class_value  # noqa: E402


def _normalize_logit(s: pd.Series, target_sum: float) -> pd.Series:
    """合計が target_sum になるよう、ロジット(log(p/(1-p)))を全馬同じだけずらす。
    掛け算で合わせる _normalize_capped と違って100%に張り付かない(11/15: 新モデルで3着内100%の馬が6頭出たため)"""
    p = s.clip(1e-4, 1 - 1e-4).to_numpy(dtype=float)
    n = len(p)
    if n <= target_sum:
        return pd.Series(np.ones(n), index=s.index)
    z = np.log(p / (1 - p))
    lo, hi = -20.0, 20.0
    for _ in range(60):
        c = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + c)))).sum() > target_sum:
            hi = c
        else:
            lo = c
    return pd.Series(1 / (1 + np.exp(-(z + (lo + hi) / 2))), index=s.index)


def _normalize_capped(s: pd.Series, target_sum: float, cap: float = 1.0) -> pd.Series:
    """sの合計がtarget_sumになるよう比例配分するが、どの値も cap(=100%) を超えないようにする。
    超えた分は、まだ超えていない馬たちに比例配分し直す(水準器のように繰り返し均す)。
    単純に s / s.sum() * target_sum とするだけだと、1頭だけ突出した予測値を持つ場合に
    100%を超える値が出てしまうことがあるため。"""
    s = s.astype(float).copy()
    fixed = pd.Series(False, index=s.index)
    remaining_target = target_sum
    for _ in range(len(s)):
        active = ~fixed
        active_sum = s[active].sum()
        if active_sum <= 0 or active.sum() == 0:
            break
        scale = remaining_target / active_sum
        scaled = s[active] * scale
        over = scaled[scaled > cap]
        if len(over) == 0:
            s[active] = scaled
            break
        s[over.index] = cap
        fixed[over.index] = True
        remaining_target -= cap * len(over)
    return s

RACE_RESULT = "data/race_result_merged.csv"
EXT_HISTORY = "data/ext_history.csv"   # 海外・地方の走り(horse_history.py)
COURSE_STATS_PATH = "data/course_stats.json"
# pace_ratio は2026-10の再学習で特徴量から外した(レース後にしか分からない値のため)。
# 実際にモデルへ渡す列は、読み込んだモデルファイルに記録された特徴量名の順に合わせる
# (古いモデルが pace_ratio を要求する場合は中立値1.0を入れる)。
NUMERIC_FEATURES = [
    "age", "weight_carry", "waku", "umaban", "field_size", "distance", "pace_ratio",
    "recent5_avg_finish", "recent5_winrate", "recent5_top3rate", "recent5_starts",
    "career_winrate", "career_top3rate", "career_starts",
    "dist_aptitude_winrate", "dist_aptitude_top3rate", "dist_aptitude_starts",
    "days_since_last", "recent5_style_ratio",
    "jockey_winrate", "jockey_top3rate", "jockey_rides",
    "trainer_winrate", "trainer_starts",
    "waku_bias_winrate", "waku_bias_n",
    "horse_weight", "weight_diff",
    "race_class", "distance_change_from_last", "weight_carry_change_from_last", "last_race_finish",
    "jockey_trainer_combo_winrate", "jockey_trainer_combo_n",
]
CATEGORICAL_FEATURES = ["surface", "baba", "weather", "sex", "dist_bucket", "track_code", "interval_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _interval_category(days):
    if days is None or (isinstance(days, float) and np.isnan(days)):
        return None
    if days <= 10:
        return "renchou"
    if days <= 27:
        return "chu1-3shu"
    if days <= 63:
        return "chu4-8shu"
    return "hisashiburi"


def build_asof_features(entries: pd.DataFrame) -> pd.DataFrame:
    """entries(出馬表)の各馬について、race_date時点より前の実績のみからasof特徴量を作る。

    【重要】DB(race_result_merged.csv)に載っている「その馬の最終レース」が古すぎる場合
    (=直近の主催者データにアクセスできず更新できていない場合)、直近成績を古いデータから
    計算すると実態と全く違う値になり、予測が暴走する(期待値が異常に高くなる等)。
    そのため、最終戦からの間隔が STALE_THRESHOLD_DAYS を超える場合は、
    「直近成績は不明」としてNaNのまま扱う(古いデータをそれらしく使わない)。
    """
    # 11/21: 180日 → 400日。DBは毎週更新されていて、半年休み明けの馬(エンブロイダリーなど)の通算成績まで消していたため。
    #        海外・地方の走りは data/ext_history.csv(horse_history.py が netkeiba の馬ページから取る)で補う
    STALE_THRESHOLD_DAYS = 400

    con = duckdb.connect()
    con.execute("PRAGMA threads=1")
    con.register("entries", entries)
    con.execute(f"""
    CREATE TABLE hist AS
    SELECT
        "馬名" AS horse, {JOCKEY_KEY_SQL} AS jockey, "調教師" AS trainer,
        CAST("レース日付" AS DATE) AS race_date,
        "競馬場コード" AS track_code, "芝・ダート区分" AS surface,
        "距離(m)" AS distance, TRY_CAST("枠番" AS INTEGER) AS waku,
        TRY_CAST("斤量" AS DOUBLE) AS weight_carry,
        TRY_CAST("着順" AS INTEGER) AS finish,
        CASE WHEN TRY_CAST("着順" AS INTEGER)=1 THEN 1 ELSE 0 END AS y_win,
        CASE WHEN TRY_CAST("着順" AS INTEGER)<=3 THEN 1 ELSE 0 END AS y_top3,
        TRY_CAST("4コーナー" AS INTEGER) AS corner4,
        TRY_CAST("人気" AS INTEGER) AS popularity,
        count(*) OVER (PARTITION BY "レースID") AS field_size,
        -- 12/26: 上り順位(そのレースで何番目に速い上りか)。軸◎/軸×の判定に使う
        CASE WHEN TRY_CAST("上り" AS DOUBLE) > 0 THEN rank() OVER (PARTITION BY "レースID", (TRY_CAST("上り" AS DOUBLE) > 0) ORDER BY TRY_CAST("上り" AS DOUBLE)) END AS ag_rk
    FROM read_csv_auto('{RACE_RESULT}', encoding='utf-8', union_by_name=true, types={{'着順': 'VARCHAR'}})
    WHERE "レース日付" IS NOT NULL AND "馬名" IS NOT NULL
    """)
    # 海外・地方の走り(DBに無いもの)を足す。頭数は netkeiba の表の値を使う
    if os.path.exists(EXT_HISTORY):
        try:
            X = pd.read_csv(EXT_HISTORY, dtype={"horse_id": str})
            if len(X):
                X = X.assign(fin_n=pd.to_numeric(X["finish"], errors="coerce"))
                c4 = X["passing"].fillna("").astype(str).str.extract(r"(\d+)$")[0]
                ext = pd.DataFrame({
                    "horse": X["horse"], "jockey": X["jockey"].map(jockey_key) if "jockey" in X else None, "trainer": None,
                    "race_date": pd.to_datetime(X["race_date"]).dt.date, "track_code": None,
                    "surface": X["surface"], "distance": pd.to_numeric(X["distance"], errors="coerce"),
                    "waku": pd.to_numeric(X["waku"], errors="coerce"), "weight_carry": pd.to_numeric(X["weight_carry"], errors="coerce"),
                    "finish": X["fin_n"], "y_win": (X["fin_n"] == 1).astype(int), "y_top3": (X["fin_n"] <= 3).astype(int),
                    "corner4": pd.to_numeric(c4, errors="coerce"), "popularity": pd.to_numeric(X["popularity"], errors="coerce"),
                    "field_size": pd.to_numeric(X["field_size"], errors="coerce"), "ag_rk": np.nan})
                ext = ext[ext["finish"].notna()]
                con.register("ext_df", ext)
                cols = ", ".join(con.execute("SELECT * FROM hist LIMIT 0").df().columns)
                con.execute(f"INSERT INTO hist SELECT {cols} FROM ext_df")
                print(f"[INFO] 海外・地方の走り {len(ext)}件({ext['horse'].nunique()}頭)をDBに足しました")
        except Exception as ex:  # noqa: BLE001
            print(f"[WARN] {EXT_HISTORY} を読めませんでした: {ex}")
    con.execute("""
    CREATE TABLE hist2 AS
    SELECT *, CASE
        WHEN distance IS NULL THEN NULL
        WHEN distance < 1400 THEN 'sprint' WHEN distance < 1800 THEN 'mile'
        WHEN distance < 2200 THEN 'middle' ELSE 'long' END AS dist_bucket
    FROM hist
    """)

    out_rows = []
    for _, e in entries.iterrows():
        rd = e["race_date"]
        distance_val = e.get("distance")
        if pd.isna(distance_val):
            db_ = None
        else:
            db_ = "sprint" if distance_val < 1400 else "mile" if distance_val < 1800 else "middle" if distance_val < 2200 else "long"
        horse_name = str(e["horse"]) if pd.notna(e.get("horse")) else None
        jockey_name = jockey_key(e.get("jockey"))
        trainer_name = normalize_trainer(e.get("trainer"))
        surface_val = str(e["surface"]) if pd.notna(e.get("surface")) else None

        h = con.execute("SELECT * FROM hist2 WHERE horse=? AND race_date<? ORDER BY race_date DESC LIMIT 5",
                         [horse_name, rd]).df()
        career = con.execute("SELECT avg(y_win) w, avg(y_top3) t3, count(*) n, max(race_date) last_date FROM hist2 WHERE horse=? AND race_date<?",
                              [horse_name, rd]).df().iloc[0]
        if surface_val and db_:
            dist_apt = con.execute("SELECT avg(y_win) w, avg(y_top3) t3, count(*) n FROM hist2 WHERE horse=? AND surface=? AND dist_bucket=? AND race_date<?",
                                    [horse_name, surface_val, db_, rd]).df().iloc[0]
        else:
            dist_apt = pd.Series({"w": np.nan, "t3": np.nan, "n": 0})
        if jockey_name:
            jockey = con.execute("""SELECT avg(y_win) w, avg(y_top3) t3, count(*) n FROM
                                     (SELECT * FROM hist2 WHERE jockey=? AND race_date<? ORDER BY race_date DESC LIMIT 200)""",
                                  [jockey_name, rd]).df().iloc[0]
        else:
            jockey = pd.Series({"w": np.nan, "t3": np.nan, "n": 0})
        if trainer_name:
            trainer = con.execute("""SELECT avg(y_win) w, count(*) n FROM hist2
                                      WHERE replace(replace(trainer,'・',''),' ','')=replace(replace(?,'・',''),' ','')
                                      AND race_date<?""",
                                   [trainer_name, rd]).df().iloc[0]
        else:
            trainer = pd.Series({"w": np.nan, "n": 0})
        waku_val = e.get("waku")
        if pd.notna(waku_val) and surface_val and db_:
            waku_b = con.execute("SELECT avg(y_win) w, count(*) n FROM hist2 WHERE track_code=? AND surface=? AND dist_bucket=? AND waku=? AND race_date<?",
                                  [e["track_code"], surface_val, db_, int(waku_val), rd]).df().iloc[0]
        else:
            waku_b = pd.Series({"w": np.nan, "n": 0})

        row = dict(e)
        row["dist_bucket"] = db_
        # 頭数: 出馬表の同じレースの馬の数(以前は常に欠損になっていて、学習時と食い違っていた)
        row["field_size"] = e.get("field_size", np.nan)
        row["pace_ratio"] = 1.0  # 出馬表の時点ではペース未確定のため中立値
        row["recent5_avg_finish"] = h["finish"].mean() if len(h) else np.nan
        row["recent5_winrate"] = h["y_win"].mean() if len(h) else np.nan
        row["recent5_top3rate"] = h["y_top3"].mean() if len(h) else np.nan
        row["recent5_starts"] = len(h)
        row["recent5_style_ratio"] = (h["corner4"] / h["field_size"]).mean() if len(h) else np.nan
        days_since_last = (pd.Timestamp(rd) - pd.Timestamp(career["last_date"])).days if pd.notnull(career["last_date"]) else np.nan
        is_stale = pd.isna(days_since_last) or days_since_last > STALE_THRESHOLD_DAYS

        if is_stale:
            # DB側のこの馬の最終戦が古すぎる(=直近の実データを持っていない)ので、
            # 直近成績だけでなく、キャリア通算成績・距離適性など「この馬固有」の
            # 特徴量はすべて不明(NaN)として扱う。古い時代の数字をそれらしく使うと、
            # 実際は下降傾向の馬を「勝率2割の実力馬」のように誤って高評価してしまう。
            #
            # ただし【脚質だけは例外】。勝率・着順は時間とともに変わる「能力・調子」の指標だが、
            # 脚質(逃げ/先行/差し/追込)は馬の性質でありキャリアを通じて比較的安定するため、
            # 古いデータからでも参考値として意味がある。表示用に残す。
            row["career_winrate"] = np.nan
            row["career_top3rate"] = np.nan
            row["career_starts"] = 0
            row["dist_aptitude_winrate"] = np.nan
            row["dist_aptitude_top3rate"] = np.nan
            row["dist_aptitude_starts"] = 0
            row["days_since_last"] = np.nan
            row["interval_category"] = None
            row["recent5_avg_finish"] = np.nan
            row["recent5_winrate"] = np.nan
            row["recent5_top3rate"] = np.nan
            row["recent5_starts"] = 0
            row["last_race_finish"] = np.nan
            row["distance_change_from_last"] = np.nan
            row["weight_carry_change_from_last"] = np.nan
            for k in ("prev_popularity", "prev2_finish", "prev_c4_minus_fin", "field_size_change"):
                row[k] = np.nan
            # 脚質のみ、古いデータからでも算出する(モデル入力には使わず表示用)
            row["recent5_style_ratio"] = np.nan
            row["style_ratio_display"] = (h["corner4"] / h["field_size"]).mean() if len(h) else np.nan
        else:
            row["career_winrate"] = career["w"]
            row["career_top3rate"] = career["t3"]
            row["career_starts"] = career["n"]
            row["dist_aptitude_winrate"] = dist_apt["w"]
            row["dist_aptitude_top3rate"] = dist_apt["t3"]
            row["dist_aptitude_starts"] = dist_apt["n"]
            row["days_since_last"] = days_since_last
            row["interval_category"] = _interval_category(days_since_last)
            row["recent5_avg_finish"] = h["finish"].mean() if len(h) else np.nan
            row["recent5_winrate"] = h["y_win"].mean() if len(h) else np.nan
            row["recent5_top3rate"] = h["y_top3"].mean() if len(h) else np.nan
            row["recent5_starts"] = len(h)
            row["recent5_style_ratio"] = (h["corner4"] / h["field_size"]).mean() if len(h) else np.nan
            row["style_ratio_display"] = row["recent5_style_ratio"]
            # 12/26: 軸◎/軸×の材料(近5走、3走以上あるときだけ): 着順のばらつき(標準偏差)・上り順位の平均
            _f = pd.to_numeric(h["finish"], errors="coerce").dropna()
            _a = pd.to_numeric(h["ag_rk"], errors="coerce").dropna()
            row["fin_std5"] = _f.std() if len(_f) >= 3 else np.nan
            row["agrk5"] = _a.mean() if len(_a) >= 3 else np.nan
            if len(h):
                last_row = h.iloc[0]
                row["last_race_finish"] = last_row["finish"]
                row["distance_change_from_last"] = e["distance"] - last_row["distance"]
                row["weight_carry_change_from_last"] = e["weight_carry"] - last_row["weight_carry"] if "weight_carry" in last_row else np.nan
                # オッズ+補正モデル(market_model.py)用: 前走の人気・前々走の着順・前走4角→着順・頭数の変化
                row["prev_popularity"] = last_row.get("popularity", np.nan)
                row["prev2_finish"] = h.iloc[1]["finish"] if len(h) >= 2 else np.nan
                row["prev_c4_minus_fin"] = (last_row["corner4"] - last_row["finish"]
                                            if pd.notna(last_row.get("corner4")) and pd.notna(last_row.get("finish")) else np.nan)
                fs = e.get("field_size", np.nan)
                row["field_size_change"] = fs - last_row["field_size"] if pd.notna(fs) and pd.notna(last_row.get("field_size")) else np.nan
            else:
                row["last_race_finish"] = np.nan
                row["distance_change_from_last"] = np.nan
                row["weight_carry_change_from_last"] = np.nan
                for k in ("prev_popularity", "prev2_finish", "prev_c4_minus_fin", "field_size_change"):
                    row[k] = np.nan

        row["jockey_winrate"] = jockey["w"]
        row["jockey_top3rate"] = jockey["t3"]
        row["jockey_rides"] = jockey["n"]
        row["trainer_winrate"] = trainer["w"]
        row["trainer_starts"] = trainer["n"]
        row["waku_bias_winrate"] = waku_b["w"]
        row["waku_bias_n"] = waku_b["n"]
        # 馬体重の増減: 出馬表に載っていればその値。無ければ欠損(以前は0固定で、学習時と食い違っていた)
        row["weight_diff"] = e.get("weight_diff", np.nan)
        # クラス: 出馬表の競争条件(race_class_text)から。無ければレース名から推定
        cls = race_class_value(e.get("race_class_text"))
        if cls is None:
            cls = race_class_value(e.get("race_name"))
        row["race_class"] = cls if cls is not None else np.nan

        # 騎手×調教師コンビの過去成績
        if jockey_name and trainer_name:
            combo = con.execute("""SELECT avg(y_win) w, count(*) n FROM hist2
                                    WHERE jockey=? AND replace(replace(trainer,'・',''),' ','')=replace(replace(?,'・',''),' ','')
                                    AND race_date<?""",
                                 [jockey_name, trainer_name, rd]).df().iloc[0]
        else:
            combo = pd.Series({"w": np.nan, "n": 0})
        row["jockey_trainer_combo_winrate"] = combo["w"]
        row["jockey_trainer_combo_n"] = combo["n"]

        out_rows.append(row)

    return pd.DataFrame(out_rows)


def predict(entries_csv: str, out_csv: str = "data/predictions.csv"):
    entries = pd.read_csv(entries_csv)
    entries["race_date"] = pd.to_datetime(entries["race_date"]).dt.date
    if "field_size" not in entries.columns or entries["field_size"].isna().all():
        entries["field_size"] = entries.groupby("race_id")["horse"].transform("count")
    feat_df = build_asof_features(entries)
    # 過去走の中身(前走の人気・タイム差・上がり・スピード指数・レース内の比較)。学習と同じ past_features.py で作る
    import past_features
    feat_df = past_features.add(feat_df, past_features.run_table(RACE_RESULT, horses=feat_df["horse"].dropna().unique()))

    for c in CATEGORICAL_FEATURES:
        feat_df[c] = feat_df[c].astype("category")
    for c in NUMERIC_FEATURES:
        feat_df[c] = pd.to_numeric(feat_df[c], errors="coerce")

    # 1/2: 予測精度モデル(acc_model.py)がオッズ更新のたびに使う要素を predictions.csv の隣に残す
    try:
        import json as _json
        _af = _json.load(open("data/acc_spec.json", encoding="utf-8"))["feats"]
        _ac = ["race_id", "umaban"] + [c for c in _af if c in feat_df.columns]
        feat_df[_ac].to_csv(os.path.join(os.path.dirname(os.path.abspath(out_csv)), "acc_feats.csv"), index=False)
    except Exception as _e:  # noqa: BLE001
        print(f"[WARN] acc_feats.csv を書けません: {_e}")

    model_win = lgb.Booster(model_file="data/model_win.txt")
    model_top3 = lgb.Booster(model_file="data/model_top3.txt")

    def _model_input(model):
        names = model.feature_name()
        X = feat_df.reindex(columns=names)
        if "pace_ratio" in names:
            X["pace_ratio"] = 1.0  # 旧モデル互換(新モデルはこの特徴量を使わない)
        return X

    feat_df["pred_win"] = model_win.predict(_model_input(model_win))
    feat_df["pred_top3"] = model_top3.predict(_model_input(model_top3))
    feat_df["pred_win_rank"] = feat_df.groupby("race_id")["pred_win"].rank(ascending=False, method="min").astype(int)
    feat_df["pred_top3_rank"] = feat_df.groupby("race_id")["pred_top3"].rank(ascending=False, method="min").astype(int)
    feat_df["pred_win_norm"] = feat_df.groupby("race_id")["pred_win"].transform(lambda s: s / s.sum())
    # 3連対率もレース内で正規化する。1レースにつき必ず3頭が3着以内に入るため、
    # 頭数に関わらずレース内合計が3(300%)になるよう揃える(生の予測値のままだと
    # レースによって合計が161%だったり450%だったりバラつき、馬同士の比較に使えないため)。
    # ただし単純に合計を揃えるだけだと1頭だけ突出した予測値がある場合に100%を超えてしまうため、
    # 100%を上限にキャップし、超えた分は他の馬に配り直す。
    feat_df["pred_top3_norm"] = feat_df.groupby("race_id")["pred_top3"].transform(lambda s: _normalize_logit(s, target_sum=3.0))
    # AI買い目・準AI買い目は旧AIの順位で検証したルールなので、旧AI(model_win_v1.txt)の順位も残す(ai_bets.py が使う)
    v1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "model_win_v1.txt")
    if os.path.exists(v1):
        m1 = lgb.Booster(model_file=v1)
        X1 = feat_df.reindex(columns=m1.feature_name()).copy()
        for c in X1.columns:
            if c in CATEGORICAL_FEATURES:
                X1[c] = X1[c].astype("category")
        try:
            feat_df["rule_score"] = m1.predict(X1)
            feat_df["rule_rank"] = feat_df.groupby("race_id")["rule_score"].rank(ascending=False, method="first").astype(int)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 旧AIの順位を出せませんでした: {e}")

    # ------------------------------------------------------------------
    # 追加ファクター(1着率・3連対率だけでは見えない情報を補う)
    #
    # 【設計方針】各馬の過去成績に依存するファクター(脚質・展開・信頼度)は、
    # DBに載っていない馬・DBが古い馬が多いと大半が「不明」になって役に立たなかった。
    # そのため、出馬表とオッズ・コース集計だけで必ず算出できるものに絞っている。
    # ------------------------------------------------------------------

    # 1) 安定度: 3連対率 ÷ 1着率。値が大きいほど「勝ち切れないが崩れにくい」タイプ、
    #    小さいほど「勝つか凡走かの一発型」。複勝・ワイド向きか単勝向きかの判断材料。
    feat_df["stability"] = (feat_df["pred_top3_norm"] / feat_df["pred_win_norm"].clip(lower=1e-6)).round(2)

    # 2) 1位との差: 1着率1位の馬との差(pt)。小さいレースほど混戦。
    feat_df["gap_from_top"] = feat_df.groupby("race_id")["pred_win_norm"].transform(
        lambda s: (s.max() - s) * 100).round(1)

    # 3) 市場との乖離: AIの評価順位と、オッズから決まる人気順位の差。
    #    プラス = 市場より AI が高く買っている(妙味)、マイナス = 過剰人気の疑い。
    #    馬券的に一番使える指標なので、オッズが取れているときは必ず出す。
    if "odds_win" in feat_df.columns:
        feat_df["market_rank"] = feat_df.groupby("race_id")["odds_win"].rank(
            ascending=True, method="min")
        feat_df["rank_diff"] = (feat_df["market_rank"] - feat_df["pred_win_rank"])
        feat_df.loc[feat_df["odds_win"].isna(), ["market_rank", "rank_diff"]] = np.nan
    else:
        feat_df["market_rank"] = np.nan
        feat_df["rank_diff"] = np.nan

    # 4) 枠順評価: そのコース(競馬場×芝ダ×距離)の実データで、その枠がどれだけ有利か。
    #    build_course_stats.py が出力した94コース分の集計(course_stats.json)を参照。
    #    1.00が平均、1.10なら平均より1割有利。脚質に依存しないので必ず算出できる。
    course_stats = {}
    if os.path.exists(COURSE_STATS_PATH):
        with open(COURSE_STATS_PATH, encoding="utf-8") as fp:
            course_stats = json.load(fp)

    def _waku_fit(row):
        if pd.isna(row.get("distance")) or pd.isna(row.get("waku")):
            return None
        code = str(row.get("track_code")).zfill(2)
        st = course_stats.get(f"{code}_{row.get('surface')}_{int(row['distance'])}")
        if not st:
            return None
        waku = row["waku"]
        zone = "inner_top3_pct" if waku <= 2 else ("outer_top3_pct" if waku >= 7 else "mid_top3_pct")
        zvals = [st[z] for z in ("inner_top3_pct", "mid_top3_pct", "outer_top3_pct") if st.get(z) is not None]
        if st.get(zone) is None or not zvals:
            return None
        return round(st[zone] / (sum(zvals) / len(zvals)), 2)
    feat_df["waku_fit"] = feat_df.apply(_waku_fit, axis=1)

    # 5) AI指数: 1着率と3連対率をまとめた0-100のスコア。
    #    レース内で最も評価が高い馬を100として相対化するので、レース間でも読みやすい。
    #    1着率を重め(7:3)に配分し、勝ち負けの評価を主軸にする。
    feat_df["ai_score"] = feat_df["pred_win_norm"] * 0.7 + (feat_df["pred_top3_norm"] / 3) * 0.3
    feat_df["ai_score"] = feat_df.groupby("race_id")["ai_score"].transform(
        lambda s: s / s.max() * 100).round(0)

    # 6) 印: 予想順位を競馬新聞でおなじみの印に変換(◎本命 ○対抗 ▲単穴 △連下)。
    MARKS = {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}
    feat_df["mark"] = feat_df["pred_win_rank"].map(MARKS).fillna("")

    # 7) 妙味判定: 期待値をもとに「買える/妥当/過剰人気」を一言で示す。
    #    オッズが取れていないレースでは空欄になる。
    def _value_tag(ev):
        if pd.isna(ev):
            return ""
        if ev >= 1.3:
            return "妙味大"
        if ev >= 1.0:
            return "妙味あり"
        if ev >= 0.75:
            return "妥当"
        return "過剰人気"
    # expected_value はこの後で計算されるため、あとでまとめて付与する

    if "odds_win" in feat_df.columns:
        feat_df["expected_value"] = (feat_df["pred_win_norm"] * feat_df["odds_win"]).round(2)
        feat_df["value_tag"] = feat_df["expected_value"].apply(_value_tag)
    else:
        feat_df["value_tag"] = ""

    # 8) レース単位の情報: 混戦度と、そのコースにおける1番人気の信頼度。
    #    上位人気で堅く収まりやすいレースか、荒れやすいレースかの目安になる。
    #    混戦度 = 1着率1位と3位の差(pt)。差が小さいほど混戦。
    def _competitiveness(s):
        top = s.nlargest(3)
        if len(top) < 3:
            return np.nan
        return round((top.iloc[0] - top.iloc[2]) * 100, 1)
    comp = feat_df.groupby("race_id")["pred_win_norm"].transform(_competitiveness)
    feat_df["race_competitiveness"] = comp

    def _course_fav(row):
        if pd.isna(row.get("distance")):
            return None
        code = str(row.get("track_code")).zfill(2)
        st = course_stats.get(f"{code}_{row.get('surface')}_{int(row['distance'])}")
        return st.get("fav_win_pct") if st else None
    feat_df["course_fav_win_pct"] = feat_df.apply(_course_fav, axis=1)

    out_cols = ["race_id", "race_date", "track_code", "horse", "umaban", "waku", "jockey",
                "pred_win_norm", "pred_top3_norm", "pred_win_rank", "pred_top3_rank",
                "mark", "ai_score", "stability", "gap_from_top",
                "rank_diff", "market_rank", "waku_fit", "value_tag",
                "race_competitiveness", "course_fav_win_pct"]
    for optional_col in ["track_name", "race_number", "race_name", "post_time", "race_class", "horse_weight", "weight_diff",
                         # 印刷用ページ・出走表で使う(馬の過去成績・条件)
                         "age", "sex", "weight_carry", "field_size", "distance", "surface", "baba", "weather",
                         "recent5_avg_finish", "recent5_top3rate", "recent5_starts", "career_starts", "career_winrate",
                         "career_top3rate", "dist_aptitude_top3rate", "dist_aptitude_starts", "days_since_last",
                         "recent5_style_ratio", "jockey_winrate", "trainer_winrate", "last_race_finish",
                         "distance_change_from_last", "weight_carry_change_from_last",
                         # オッズ+補正モデル(market_model.py)の要素。オッズ更新のたびに印を作り直すので残す
                         "prev_popularity", "prev2_finish", "prev_c4_minus_fin", "field_size_change", "prev_c1_rel", "prev_l3rank_rel",
                         "jockey_trainer_combo_winrate", "rule_rank", "rule_score",
                         # 新聞(印刷)用: スピード指数(過去3走の最高・前走・同じ芝ダの最高)と上がりの速さ
                         "s_best3", "s1", "s_best_sf", "l3z_best3", "h3_best_margin",
                         "fin_std5", "agrk5"]:
        if optional_col in feat_df.columns:
            out_cols.append(optional_col)
    if "odds_win" in feat_df.columns:
        out_cols += ["odds_win", "expected_value"]
    result = feat_df[out_cols]
    if "odds_win" in result.columns:
        # オッズがそろったレースは、1着率・印をオッズ+補正モデルで作り直す(旧AIの値は lgb_win / lgb_top3 に残る)
        import market_model
        result = market_model.apply(result)
        result["market_rank"] = result.groupby("race_id")["odds_win"].rank(ascending=True, method="min")
        result["rank_diff"] = result["market_rank"] - result["pred_win_rank"]
        _p = result["mm_win"].where(result["mm_win"].notna(), result["pred_win_norm"]) if "mm_win" in result.columns else result["pred_win_norm"]
        result["expected_value"] = (_p * result["odds_win"]).round(2)
    if "odds_win" in result.columns:
        try:   # 1/2: 予測精度モデルの1着率と単勝の狙い(acc_model.py)
            import acc_model
            result = acc_model.apply(result, os.path.join(os.path.dirname(os.path.abspath(out_csv)), "acc_feats.csv"))
        except Exception as _e:  # noqa: BLE001
            print(f"[WARN] acc_model: {_e}")
    result = result.sort_values(["race_id", "pred_win_rank"])
    result.to_csv(out_csv, index=False)
    print(f"予測結果を {out_csv} に出力しました({len(result)}頭)")
    return result


if __name__ == "__main__":
    entries_csv = sys.argv[1] if len(sys.argv) > 1 else "data/sample_entries.csv"
    predict(entries_csv)
