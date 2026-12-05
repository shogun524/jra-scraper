"""
軸馬(3着内に来る馬)のモデル(12/5)。
近走・キャリア・距離適性・騎手・調教師・馬体重・斤量・枠などの出馬表の材料 + レース内での比較(順位・平均との差) + 単勝オッズ を
LightGBM で学習した「3着内率」。AIの1着率だけでなく、いろいろな材料をまとめて見る。
  2023年までで学習 → 2024〜2026年で確認(1年ずつ):
    3着内率80%以上(1レース0.13頭): 実際の3着内 87〜89%・複勝回収 94〜95%
    3着内率70〜80%(0.28〜0.30頭):  実際の3着内 75〜79%・複勝回収 87〜91%
    (1番人気は 3着内 65〜67%・複勝回収 84〜86%)
  本番のモデル(data/jiku_model.txt)は2015〜2026/11の全期間で学習(420本)。学習は kwork/j_jiku_prod.py。
"""
import os

import numpy as np
import pandas as pd

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "jiku_model.txt")
NUM = ['age', 'career_starts', 'career_top3rate', 'career_winrate', 'days_since_last', 'dist_aptitude_starts', 'dist_aptitude_top3rate', 'distance',
       'distance_change_from_last', 'field_size', 'horse_weight', 'jockey_trainer_combo_winrate', 'jockey_winrate', 'last_race_finish', 'race_class',
       'recent5_avg_finish', 'recent5_starts', 'recent5_style_ratio', 'recent5_top3rate', 'trainer_winrate', 'umaban', 'waku', 'weight_carry',
       'weight_carry_change_from_last', 'weight_diff']
CAT = ['surface', 'baba', 'weather', 'sex', 'track_code']
REL = [c for c in NUM if c not in ('umaban', 'waku', 'field_size', 'distance', 'race_class')]
def build(df):
    df = df.copy()
    for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce')
    g = df.groupby('race_id')
    for c in REL:
        df[c + '_xr'] = g[c].rank(pct=True); df[c + '_xd'] = df[c] - g[c].transform('mean')
    q = 1 / pd.to_numeric(df.odds_win, errors='coerce').where(lambda x: x > 0)
    df['mk_p'] = (q / q.groupby(df.race_id).transform('sum')).fillna(0)
    df['mk_lp'] = np.log(df.mk_p.clip(1e-4)); df['mk_rk'] = df.groupby('race_id').mk_p.rank(ascending=False)
    df['track_code'] = pd.to_numeric(df['track_code'], errors='coerce').fillna(0).astype(int).astype(str).str.zfill(2)   # 学習時は '06' の形
    for c in CAT: df[c] = df[c].astype(str)
    return df
FEATS = NUM + CAT + [c + '_xr' for c in REL] + [c + '_xd' for c in REL] + ['mk_p', 'mk_lp', 'mk_rk']


_M = None


def predict(df: pd.DataFrame) -> pd.Series:
    """predictions.csv の行(1行1頭)に 3着内率(0〜1)を返す。オッズの無いレースや失敗時は NaN"""
    global _M
    import lightgbm as lgb
    if _M is None:
        _M = lgb.Booster(model_file=MODEL)
    d = build(df)
    for c in CAT:
        d[c] = d[c].astype("category")
    ok = pd.to_numeric(df["odds_win"], errors="coerce").groupby(df["race_id"]).transform(lambda s: s.notna().all() and (s > 0).all())
    out = pd.Series(np.nan, index=df.index)
    if ok.any():
        out[ok] = _M.predict(d.loc[ok, FEATS])
    return out
