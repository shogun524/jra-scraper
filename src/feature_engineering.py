"""
JRA競馬AI - 特徴量エンジニアリング
race_result.csv / laptime.csv を元に、馬単位の予測用特徴量テーブルを構築する。

重要: 全ての集計特徴量は「そのレースより前のデータのみ」を使う(リーク防止)。
出力: data/features.parquet
"""
import duckdb
import os
import time

RACE_RESULT = "data/race_result_merged.csv"
LAPTIME = "data/laptime.csv"
OUT_PARQUET = "data/features.parquet"

t0 = time.time()
con = duckdb.connect()
con.execute("PRAGMA threads=1")  # 1CPU環境向け

print("[1/6] ベーステーブル読み込み...")
con.execute(f"""
CREATE TABLE base AS
SELECT
    "レース馬番ID"        AS row_id,
    "レースID"            AS race_id,
    CAST("レース日付" AS DATE) AS race_date,
    "競馬場コード"        AS track_code,
    "芝・ダート区分"      AS surface,
    "距離(m)"             AS distance,
    "馬場状態1"           AS baba,
    "天候"                AS weather,
    TRY_CAST("枠番" AS INTEGER) AS waku,
    TRY_CAST("馬番" AS INTEGER) AS umaban,
    "馬名"                AS horse,
    "性別"                AS sex,
    TRY_CAST("馬齢" AS INTEGER) AS age,
    TRY_CAST("斤量" AS DOUBLE) AS weight_carry,
    -- 騎手は照合用キー(記号除去+先頭3文字)。結果ページと出馬表で名前の長さが違うため
    left(regexp_replace("騎手", '^[▲△☆★◇]+|[.．・ 　]', '', 'g'), 3) AS jockey,
    "調教師"              AS trainer,
    TRY_CAST("着順" AS INTEGER) AS finish,
    TRY_CAST("単勝" AS DOUBLE) AS odds_win,
    TRY_CAST("人気" AS INTEGER) AS popularity,
    TRY_CAST("馬体重" AS INTEGER) AS horse_weight,
    TRY_CAST("場体重増減" AS INTEGER) AS weight_diff,
    TRY_CAST("上り" AS DOUBLE) AS last3f,
    TRY_CAST("4コーナー" AS INTEGER) AS corner4,
    TRY_CAST("1コーナー" AS INTEGER) AS corner1,
    -- 競争条件(例:"4歳以上500万下","3歳未勝利","4歳以上オープン")からクラスの序列を推定。
    -- 新スキーマ(2021年8月以降のスクレイピング分)にはこの列自体が無いためNULLになる(欠損として扱われる)。
    -- 2026-10以降の取り直し分は scrape_race_result.parse_race_class_text が「3歳以上1勝クラス」形式で入れる。
    -- 全角数字が混ざっていても拾えるよう、数字だけ半角に変換してから判定する。
    CASE
        WHEN "競争条件" IS NULL THEN NULL
        WHEN "競争条件" LIKE '%新馬%' THEN 0
        WHEN "競争条件" LIKE '%未勝利%' OR "競争条件" LIKE '%未出走%' THEN 1
        WHEN translate("競争条件", '０１２３４５６７８９', '0123456789') LIKE '%1勝クラス%' THEN 5
        WHEN translate("競争条件", '０１２３４５６７８９', '0123456789') LIKE '%2勝クラス%' THEN 9
        WHEN translate("競争条件", '０１２３４５６７８９', '0123456789') LIKE '%3勝クラス%' THEN 14
        WHEN "競争条件" LIKE '%オープン%' THEN 20
        WHEN regexp_extract(translate("競争条件", '０１２３４５６７８９', '0123456789'), '(\\d+)万下', 1) != ''
            THEN TRY_CAST(regexp_extract(translate("競争条件", '０１２３４５６７８９', '0123456789'), '(\\d+)万下', 1) AS DOUBLE) / 100
        ELSE NULL
    END AS race_class
FROM read_csv_auto('{RACE_RESULT}', encoding='utf-8', union_by_name=true, types={{'着順': 'VARCHAR'}})
WHERE "レース日付" IS NOT NULL AND "馬名" IS NOT NULL
""")
n = con.execute("SELECT count(*) FROM base").fetchone()[0]
print(f"  -> {n:,} 行  ({time.time()-t0:.1f}s)")

print("[2/6] レース単位の付随情報(頭数・距離帯・ラップ)...")
con.execute("""
CREATE TABLE base2 AS
SELECT
    b.*,
    count(*) OVER (PARTITION BY race_id) AS field_size,
    CASE
        WHEN distance IS NULL THEN NULL
        WHEN distance < 1400 THEN 'sprint'
        WHEN distance < 1800 THEN 'mile'
        WHEN distance < 2200 THEN 'middle'
        ELSE 'long'
    END AS dist_bucket,
    CASE WHEN finish = 1 THEN 1 ELSE 0 END AS y_win,
    CASE WHEN finish IS NOT NULL AND finish <= 3 THEN 1 ELSE 0 END AS y_top3
FROM base b
""")

# 【2026-10 修正】pace_ratio は「そのレース自身の前半ペース」で、レースが終わるまで分からない値。
# 学習時だけ実際の値を使い、予測時は1.0固定にしていたため、学習と予測で中身が食い違っていた
# (答えを見ながら学習しているのと同じ)。モデルの特徴量からは外し、列だけ互換のため残す。
# laptime.csv はリリースに含まれていないので、無ければ NULL にする。
print("[3/6] ラップ(参考列のみ。モデルには使わない)...")
if os.path.exists(LAPTIME):
    con.execute(f"""
    CREATE TABLE lap AS
    SELECT
        "レースID" AS race_id,
        TRY_CAST("前半3ハロン" AS DOUBLE) AS early3f,
        TRY_CAST("上がり3ハロン" AS DOUBLE) AS late3f
    FROM read_csv_auto('{LAPTIME}', encoding='utf-8')
    """)
    con.execute("""
    CREATE TABLE base3 AS
    SELECT b.*, l.early3f, l.late3f,
        l.early3f / NULLIF(AVG(l.early3f) OVER (PARTITION BY b.track_code, b.surface, b.dist_bucket), 0) AS pace_ratio
    FROM base2 b
    LEFT JOIN lap l USING (race_id)
    """)
else:
    print(f"  -> {LAPTIME} が無いのでスキップ")
    con.execute("""
    CREATE TABLE base3 AS
    SELECT b.*, NULL::DOUBLE AS early3f, NULL::DOUBLE AS late3f, NULL::DOUBLE AS pace_ratio
    FROM base2 b
    """)

print("[4/6] 馬別の過去成績特徴量(直近5走・キャリア通算, リーク防止)...")
con.execute("""
CREATE TABLE horse_feat AS
SELECT *,
    -- 直近5走(このレースより前)
    AVG(finish)  OVER w5 AS recent5_avg_finish,
    AVG(y_win)   OVER w5 AS recent5_winrate,
    AVG(y_top3)  OVER w5 AS recent5_top3rate,
    COUNT(*)     OVER w5 AS recent5_starts,
    -- キャリア通算(このレースより前)
    AVG(y_win)   OVER wc AS career_winrate,
    AVG(y_top3)  OVER wc AS career_top3rate,
    COUNT(*)     OVER wc AS career_starts,
    -- 同コース×同馬場×同距離帯での適性(このレースより前)
    AVG(y_win)   OVER wd AS dist_aptitude_winrate,
    AVG(y_top3)  OVER wd AS dist_aptitude_top3rate,
    COUNT(*)     OVER wd AS dist_aptitude_starts,
    -- 前走からの間隔(日数)
    date_diff('day', LAG(race_date) OVER wo, race_date) AS days_since_last,
    -- 脚質指標: このレースより前の平均(4コーナー通過順位/頭数) -> 0に近いほど先行, 1に近いほど追込
    AVG(corner4 * 1.0 / NULLIF(field_size,0)) OVER w5 AS recent5_style_ratio,
    -- 前走からの距離変化・斤量変化(距離延長/短縮や斤量増減への適応を捉える)
    distance - LAG(distance) OVER wo AS distance_change_from_last,
    weight_carry - LAG(weight_carry) OVER wo AS weight_carry_change_from_last,
    -- 前走の着順(直近5走平均より、直前1走そのものの方が効くこともあるため個別に持つ)
    LAG(finish) OVER wo AS last_race_finish
FROM base3
WINDOW
    wo AS (PARTITION BY horse ORDER BY race_date, race_id),
    w5 AS (PARTITION BY horse ORDER BY race_date, race_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING),
    wc AS (PARTITION BY horse ORDER BY race_date, race_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
    wd AS (PARTITION BY horse, surface, dist_bucket ORDER BY race_date, race_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
""")
# 間隔を「連闘/中1-3週/中4-8週/久しぶり」のカテゴリに変換(生の日数より閾値的な効き方をすることが多いため)
con.execute("""
ALTER TABLE horse_feat ADD COLUMN interval_category VARCHAR
""")
con.execute("""
UPDATE horse_feat SET interval_category = CASE
    WHEN days_since_last IS NULL THEN NULL
    WHEN days_since_last <= 10 THEN 'renchou'
    WHEN days_since_last <= 27 THEN 'chu1-3shu'
    WHEN days_since_last <= 63 THEN 'chu4-8shu'
    ELSE 'hisashiburi'
END
""")

print("[5/6] 騎手・調教師・枠番トラックバイアス・騎手×調教師コンビの過去統計(リーク防止)...")
con.execute("""
CREATE TABLE full_feat AS
SELECT *,
    -- 騎手: 直近200騎乗の成績
    AVG(y_win)  OVER wj AS jockey_winrate,
    AVG(y_top3) OVER wj AS jockey_top3rate,
    COUNT(*)    OVER wj AS jockey_rides,
    -- 調教師: 通算成績
    AVG(y_win)  OVER wt AS trainer_winrate,
    COUNT(*)    OVER wt AS trainer_starts,
    -- 枠番トラックバイアス: 同コース×同馬場種別×同距離帯×同枠番の過去勝率(このレースより前)
    AVG(y_win)  OVER wk AS waku_bias_winrate,
    COUNT(*)    OVER wk AS waku_bias_n,
    -- 騎手×調教師コンビの相性(このコンビでの過去勝率。特定の厩舎で主戦を任される騎手などの強さを捉える)
    AVG(y_win)  OVER wjt AS jockey_trainer_combo_winrate,
    COUNT(*)    OVER wjt AS jockey_trainer_combo_n
FROM horse_feat
WINDOW
    -- 11/29: 「前の行まで」だと同じレースの同じ枠(2頭目)・同じ厩舎の2頭目が、同じレースの結果を見てしまっていた(リーク)。
    -- 本番の予想は前日に作るので、同じ日の結果も使わない(前日まで)に統一する
    wj AS (PARTITION BY jockey ORDER BY race_date RANGE BETWEEN INTERVAL 365 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING),
    wt AS (PARTITION BY trainer ORDER BY race_date RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 1 DAY PRECEDING),
    wk AS (PARTITION BY track_code, surface, dist_bucket, waku ORDER BY race_date RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 1 DAY PRECEDING),
    wjt AS (PARTITION BY jockey, trainer ORDER BY race_date RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 1 DAY PRECEDING)
""")

print("[6/6] Parquet書き出し...")
con.execute(f"COPY full_feat TO '{OUT_PARQUET}' (FORMAT PARQUET)")
n2 = con.execute("SELECT count(*) FROM full_feat").fetchone()[0]
print(f"  -> {n2:,} 行を {OUT_PARQUET} へ出力  (合計 {time.time()-t0:.1f}s)")
