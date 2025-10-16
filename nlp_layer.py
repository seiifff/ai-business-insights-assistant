import os
import pandas as pd

USE_OPENAI = bool(os.environ.get("OPENAI_API_KEY"))

def simple_query_router(text: str) -> str:
    t = text.lower().strip()
    if "top" in t and ("product" in t or "sku" in t):
        return "TOP_PRODUCTS"
    if "region" in t or "country" in t or "market" in t or "city" in t:
        return "SALES_BY_REGION"
    if "year" in t or "last year" in t:
        return "SALES_BY_YEAR"
    if "forecast" in t or "predict" in t:
        return "FORECAST"
    if "churn" in t or "classif" in t:
        return "CLASSIFY"
    return "GENERIC"

def llm_answer(prompt: str, context: str = "") -> str:
    if not USE_OPENAI:
        return f"{prompt}\n\n{context}".strip()
    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
        msg = f"You are a BI analyst. Answer clearly and concisely.\nContext:\n{context}\n\nUser question:\n{prompt}"
        out = llm.invoke(msg)
        return getattr(out, "content", str(out))
    except Exception:
        return f"(LLM fallback) {prompt}\n\n{context}"

def run_query(intent: str, df: pd.DataFrame, date_col: str, target_col: str, product_col, region_col):
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col, target_col])
    if intent == "TOP_PRODUCTS" and product_col:
        return d.groupby(product_col, as_index=False)[target_col].sum().sort_values(target_col, ascending=False).head(10)
    if intent == "SALES_BY_REGION" and region_col:
        return d.groupby(region_col, as_index=False)[target_col].sum().sort_values(target_col, ascending=False)
    if intent == "SALES_BY_YEAR":
        d["_year"] = d[date_col].dt.year
        return d.groupby("_year", as_index=False)[target_col].sum().sort_values("_year")
    d["_month"] = d[date_col].dt.to_period("M").dt.to_timestamp()
    return d.groupby("_month", as_index=False)[target_col].sum().sort_values("_month")
