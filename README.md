# InsightSQL

A web app for **customer churn analytics**. Upload a customer CSV (or use the built-in sample data), ask a question in plain English, and get real SQL results, charts, business recommendations, and churn risk predictions.

**Live Demo:** https://insightsql-bab7.onrender.com

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7.svg)](https://insightsql-bab7.onrender.com)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![DuckDB](https://img.shields.io/badge/SQL-DuckDB-yellow.svg)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## What It Does

1. **Ask Questions (SQL Analytics):** Type a plain-English question like *"Which contract type has the highest churn?"*. The app writes and runs **DuckDB SQL** on your data, checks the math automatically, and draws an interactive **Plotly** chart.
2. **Predict Risk (Machine Learning):** Click **Train & Predict** to train a `scikit-learn` Logistic Regression model on your dataset. It shows test-set metrics (`ROC-AUC`, `Accuracy`, `Precision`, `Recall`), the **top factors driving churn**, and the **top 15 active customers most likely to leave next**.
3. **Take Action (Recommendations & ROI):** Separates facts from interpretations, suggests next steps, and includes a **What-If Revenue Simulator** slider to estimate money saved if churn drops.

---

## Key Features

- Works **offline out of the box** (no API key required)
- **Editable SQL Editor** (`Ctrl+Enter` to re-run safely in read-only mode)
- **Upload any churn CSV** or use the included sample datasets (`telco_churn.csv`, `sample_saas_churn.csv`)
- **Automated validation checks** so numbers stay accurate (0–100% bounds, non-negative counts, ratio checks)
- **One-click exports** (download results/at-risk lists as CSV or print/save a clean PDF report)

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, DuckDB, Pandas, scikit-learn
- **Frontend:** Plain HTML, CSS, JavaScript, Plotly (no build step needed)
- **Optional AI:** Google Gemini API (`google-genai`)
- **Testing:** pytest

---

## Quick Start

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python run.py
```

Open **http://localhost:8000** in your browser.  
API docs are available at **http://localhost:8000/docs**.

---

## Optional: Gemini API Key

The app works without an API key using built-in deterministic logic. To enable live Gemini AI mode, copy `.env.example` to `.env` and add your key from [Google AI Studio](https://aistudio.google.com/app/apikey):

```env
GEMINI_API_KEY=your_api_key_here
```

---

## Tests

```powershell
pytest tests/ -q
```

---

## License

MIT License — see [LICENSE](LICENSE).
