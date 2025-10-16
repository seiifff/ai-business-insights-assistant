import argparse
import os
import pandas as pd
from utils import infer_cols

def build_dim_date(df, date_col):
    d = pd.DataFrame({"date": pd.date_range(df[date_col].min(), df[date_col].max(), freq="D")})
    d["Year"] = d["date"].dt.year
    d["Quarter"] = d["date"].dt.quarter
    d["Month"] = d["date"].dt.month
    d["MonthName"] = d["date"].dt.month_name()
    d["Day"] = d["date"].dt.day
    d["DateKey"] = d["date"].dt.strftime("%Y%m%d").astype(int)
    return d

def main(input_csv, out_dir, date_col=None, target_col=None):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_csv)
    if not date_col or not target_col:
        d, t, p, r = infer_cols(df)
        date_col = date_col or d
        target_col = target_col or t

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    fact = df.dropna(subset=[date_col, target_col]).copy()
    fact["DateKey"] = fact[date_col].dt.strftime("%Y%m%d").astype(int)
    fact.to_csv(os.path.join(out_dir, "fact_sales.csv"), index=False)

    dim_date = build_dim_date(fact, date_col)
    dim_date.to_csv(os.path.join(out_dir, "dim_date.csv"), index=False)

    # Optional dims (auto-detect)
    for hint, fname, keyname in [("product", "dim_product.csv", "ProductKey"),
                                 ("region",  "dim_region.csv",  "RegionKey")]:
        for c in df.columns:
            if hint in c.lower():
                dim = df[[c]].drop_duplicates().reset_index(drop=True).copy()
                dim[keyname] = dim.index + 1
                dim.to_csv(os.path.join(out_dir, fname), index=False)
                break

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--date_col", default=None)
    ap.add_argument("--target_col", default=None)
    args = ap.parse_args()
    main(args.input_csv, args.out_dir, args.date_col, args.target_col)
