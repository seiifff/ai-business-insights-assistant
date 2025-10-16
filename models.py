import pandas as pd
import numpy as np
from typing import Dict, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
import warnings

def fit_prophet(ts: pd.DataFrame, date_col: str, target_col: str, horizon: int = 30):
    from prophet import Prophet
    dfp = ts.rename(columns={date_col:"ds", target_col:"y"})
    m = Prophet()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(dfp)
        future = m.make_future_dataframe(periods=horizon)
        forecast = m.predict(future)
    return m, forecast

def fit_linear_forecast(ts: pd.DataFrame, date_col: str, target_col: str, horizon: int = 30):
    d = ts.copy().reset_index(drop=True)
    d["_t"] = np.arange(len(d))
    X = d[["_t"]]
    y = d[target_col]
    lr = LinearRegression().fit(X, y)
    future_idx = np.arange(len(d), len(d)+horizon)
    yhat = lr.predict(future_idx.reshape(-1,1))
    freq = pd.infer_freq(d[date_col]) or "D"
    future_dates = pd.date_range(d[date_col].iloc[-1], periods=horizon+1, freq=freq)[1:]
    out = pd.DataFrame({date_col: future_dates, "yhat": yhat})
    return lr, out

def evaluate_regression(y_true, y_pred) -> Dict[str, float]:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(mean_squared_error(y_true, y_pred, squared=False)),
            "R2": float(r2_score(y_true, y_pred))}

def fit_classification(preprocess, X_train, y_train, model="logreg"):
    from sklearn.pipeline import Pipeline
    clf = LogisticRegression(max_iter=1000) if model=="logreg" else RandomForestClassifier(n_estimators=200, random_state=42)
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    return pipe

def classify_metrics(model, X_test, y_test):
    yhat = model.predict(X_test)
    return {"accuracy": float(accuracy_score(y_test, yhat))}

def segment_kmeans(X: pd.DataFrame, k: int = 4, random_state: int = 42):
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    lab = km.fit_predict(X.select_dtypes(include=[np.number]).fillna(0))
    return km, lab
