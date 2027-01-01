"""JRA 2つのモデル用のデータを作る(1行1頭・2008年〜)。 python tools/jra2/build.py /tmp/jra2/ds.parquet"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import duckdb, pandas as pd
import past_features
from walkforward_preds import NUM, CAT
EXTRA = ["race_id", "race_date", "horse", "jockey", "trainer", "finish", "y_win", "y_top3", "odds_win", "popularity"]
cols = ", ".join(f'"{c}"' for c in dict.fromkeys(EXTRA + NUM + CAT))
df = duckdb.connect().execute(f"SELECT {cols} FROM 'data/features.parquet' WHERE race_date >= DATE '2008-01-01'").df()
print("rows", len(df), flush=True)
df = past_features.add(df, past_features.run_table("data/race_result_merged.csv"))
df["race_date"] = pd.to_datetime(df.race_date)
df.to_parquet(sys.argv[1])
print("done", len(df), df.race_id.nunique())
