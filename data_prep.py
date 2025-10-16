import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from utils import infer_cols

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def prepare_timeseries(df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
    d = df[[date_col, target_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col, target_col])
    d = d.groupby(date_col, as_index=False)[target_col].sum()
    d = d.sort_values(date_col)
    return d

def supervised_split(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
        ],
        remainder="drop"
    )
    return pre, *train_test_split(X, y, test_size=test_size, random_state=random_state)

def infer_or_default(df: pd.DataFrame):
    from utils import infer_cols as _infer
    date_col, target_col, product_col, region_col = _infer(df)
    if target_col is None:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = numeric[0] if numeric else None
    return date_col, target_col, product_col, region_col
