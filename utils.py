import pandas as pd
import numpy as np

DATE_HINTS = ["date", "order_date", "invoice_date", "datetime", "time", "period"]
TARGET_HINTS = ["sales", "revenue", "amount", "total", "qty", "quantity", "close", "profit"]
PRODUCT_HINTS = ["product", "item", "sku"]
REGION_HINTS = ["region", "country", "state", "city", "market"]

def infer_date_col(df: pd.DataFrame):
    best = (0, None)
    for c in df.columns:
        lc = str(c).lower()
        sc = 0
        if any(h in lc for h in DATE_HINTS): sc += 2
        try:
            pd.to_datetime(df[c].dropna().iloc[:10], errors="raise")
            sc += 1
        except Exception:
            pass
        if sc > best[0]: best = (sc, c)
    return best[1]

def infer_target_col(df: pd.DataFrame):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    best = (-1, None)
    for c in numeric:
        lc = str(c).lower()
        sc = 1 if any(h in lc for h in TARGET_HINTS) else 0
        sc += float(df[c].nunique())/max(len(df),1)
        if sc > best[0]: best = (sc, c)
    if best[1] is None and numeric: return numeric[0]
    return best[1]

def _first_match(cols, hints):
    for c in cols:
        if any(h in str(c).lower() for h in hints): return c
    return None

def infer_cols(df: pd.DataFrame):
    date_col = infer_date_col(df)
    target_col = infer_target_col(df)
    product_col = _first_match(df.columns, PRODUCT_HINTS)
    region_col  = _first_match(df.columns, REGION_HINTS)
    return date_col, target_col, product_col, region_col

def kpi_summary(df: pd.DataFrame, target_col: str, date_col: str) -> pd.DataFrame:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col, target_col])
    d["_month"] = d[date_col].dt.to_period("M").dt.to_timestamp()
    kpis = {
        "total": d[target_col].sum(),
        "avg": d[target_col].mean(),
        "min": d[target_col].min(),
        "max": d[target_col].max(),
        "months": d["_month"].nunique(),
        "rows": len(d),
    }
    return pd.DataFrame([kpis])
