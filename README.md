# AI-Driven Business Insights Assistant

A small, practical app for exploring business data, forecasting trends, and asking questions in plain English.

**What you get**
- Streamlit dashboard (KPIs, trends, forecasting, quick segmentation).
- Natural language Q&A (uses OpenAI if a key is set; otherwise a simple rules fallback).
- Ready-to-import Power BI exports (fact + dimensions).
- Colab notebook that boots the app and prints a shareable public URL.

**Quick Start (Colab)**
1. Upload this folder (or the zip) to Colab and `cd` into it.
2. Install:
   ```python
   %pip -q install -r requirements.txt
   ```
3. Optional: enable LLM answers
   ```python
   import os
   os.environ["OPENAI_API_KEY"] = "sk-..."
   ```
4. Run the launcher cell in `notebook_colab.ipynb` (or use the one-cell launcher in the notebook). It prints a **Public URL**.
5. In the app sidebar, pick your **Date** and **Target** columns. You can upload a CSV or use `train.csv` included here.

**Columns detected from your data**
- Date: `Order Date`
- Target: `Sales`
- Product: `Product ID`
- Region: `Country`

Change these anytime in the sidebar. The defaults above live in `config/columns.json`.

**Local run (optional)**
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

**Power BI export**
```bash
python powerbi_export.py --input_csv train.csv --out_dir powerbi_out
```
This creates `fact_sales.csv`, `dim_date.csv`, and optional `dim_product.csv` / `dim_region.csv`.

---
**Stack**: Python, Pandas, scikit-learn, Prophet, Plotly, Streamlit, LangChain/OpenAI.
