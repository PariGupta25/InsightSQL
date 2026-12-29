"""
FastAPI Backend Server for InsightSQL.
Replaces Streamlit with a lightweight REST API serving a plain HTML/CSS/JS frontend.
"""

import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agents.insight_generator import InsightGenerator
from app.agents.planner import AnalysisPlanner
from app.agents.predictor import ChurnRiskPredictor
from app.agents.profiler import DataProfiler
from app.agents.recommender import BusinessRecommender
from app.execution.executor import ExecutionEngine
from app.utils.helpers import has_gemini_api_key
from app.validation.validator import ResultValidator
from app.visualization.charts import ChartGenerator

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="InsightSQL API",
    description="Verified SQL Business Analytics & Churn Intelligence — REST API",
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

EXAMPLE_QUESTIONS: List[str] = [
    "Which contract type has the highest churn?",
    "Does tenure affect churn?",
    "Which customer segment should we prioritize for retention?",
    "Which segment represents the highest revenue risk?",
    "Why are customers churning?",
]

# In-memory active dataset state
_state: Dict[str, Any] = {
    "dataset_name": "",
    "active_df": None,
    "profile": None,
    "api_key_source": None,  # "ui", "env", or None
}


def _to_json_safe(value: Any) -> Any:
    """Recursively converts pandas/numpy/float special values into strict JSON-safe types."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    # Handle numpy/pandas scalars
    if hasattr(value, "item"):
        try:
            return _to_json_safe(value.item())
        except Exception:
            pass
    if pd.isna(value):
        return None
    return str(value)


def _df_to_records(df: Optional[pd.DataFrame], limit: Optional[int] = None) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"columns": [], "rows": []}
    subset = df.head(limit) if limit is not None else df
    columns = [str(c) for c in subset.columns]
    rows = [[_to_json_safe(val) for val in row] for row in subset.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows}


def _load_sample_dataset() -> pd.DataFrame:
    sample_path = ROOT_DIR / "data" / "telco_churn.csv"
    if sample_path.exists():
        return pd.read_csv(sample_path)
    from data.generate_sample_data import generate_telco_churn_data

    return generate_telco_churn_data(n_samples=2500)


def _set_active_dataframe(raw_df: pd.DataFrame, name: str) -> None:
    active_df = DataProfiler.clean_dataset(raw_df)
    profile = DataProfiler.profile_dataframe(active_df)
    _state["dataset_name"] = name
    _state["active_df"] = active_df
    _state["profile"] = profile


def _ensure_dataset_loaded() -> None:
    if _state["active_df"] is None or _state["profile"] is None:
        _set_active_dataframe(_load_sample_dataset(), "IBM Telco Churn Sample")


def _get_llm_status() -> Dict[str, Any]:
    env_active = has_gemini_api_key()
    source = _state["api_key_source"] if _state["api_key_source"] else ("env" if env_active else None)
    if not env_active:
        source = None
    return {
        "active": env_active,
        "source": source,
        "mode": "Gemini AI Mode" if env_active else "Offline / Deterministic Mode",
    }


def _build_dataset_payload() -> Dict[str, Any]:
    _ensure_dataset_loaded()
    active_df: pd.DataFrame = _state["active_df"]
    profile: Dict[str, Any] = _state["profile"]
    target_info = profile.get("target_info") or {}

    schema_rows = []
    for col, meta in (profile.get("columns_summary") or {}).items():
        schema_rows.append(
            {
                "column": col,
                "dtype": meta.get("dtype", ""),
                "unique_count": _to_json_safe(meta.get("unique_count", 0)),
                "null_count": _to_json_safe(meta.get("null_count", 0)),
                "null_pct": _to_json_safe(meta.get("null_pct", 0)),
                "sample_values": [str(v) for v in (meta.get("sample_values") or [])[:4]],
            }
        )

    return _to_json_safe(
        {
            "dataset_name": _state["dataset_name"],
            "kpis": {
                "total_rows": profile.get("total_rows", 0),
                "total_columns": profile.get("total_columns", 0),
                "baseline_churn_rate_pct": target_info.get("baseline_churn_rate_pct", 0.0),
                "missing_cells_pct": profile.get("missing_cells_pct", 0.0),
                "duplicate_rows": profile.get("duplicate_rows", 0),
            },
            "preview": _df_to_records(active_df, limit=10),
            "schema": schema_rows,
            "example_questions": EXAMPLE_QUESTIONS,
            "llm_status": _get_llm_status(),
        }
    )


_DOMAIN_KEYWORDS = {
    "churn", "churned", "churning", "attrition", "retain", "retention", "leave", "leaving",
    "cancel", "canceled", "cancelled", "customer", "customers", "subscriber", "subscribers",
    "user", "users", "segment", "segments", "contract", "contracts", "plan", "plans",
    "tenure", "revenue", "charge", "charges", "bill", "billing", "monthly", "total",
    "price", "pricing", "cost", "risk", "risky", "priority", "prioritize", "highest",
    "lowest", "most", "least", "compare", "comparison", "affect", "impact", "driver",
    "drivers", "reason", "reasons", "why", "which", "rate", "rates", "count", "average",
    "avg", "sum", "trend", "trends", "group", "category", "distribution", "breakdown",
    "payment", "internet", "service", "support", "ticket", "tickets", "region", "senior",
    "partner", "dependent", "dependents", "gender", "phone", "streaming", "security",
    "backup", "device", "paperless", "data", "dataset", "column", "loyal", "loyalty",
}


def _is_gibberish_token(word: str) -> bool:
    """Detects random keyboard mash tokens like 'asdfghjkl' or 'qqqqq'."""
    if len(word) < 5:
        return False
    # Repeated single character
    if len(set(word)) <= 2:
        return True
    # No vowels in a long word
    if not re.search(r"[aeiouy]", word):
        return True
    # Very long consonant cluster (5+ consonants in a row)
    if re.search(r"[^aeiouy]{6,}", word):
        return True
    return False


def _validate_business_question(question: str, profile: Dict[str, Any]) -> Optional[str]:
    """
    Validates that the user's question is meaningful and relevant to the active dataset.
    Returns an error message string if invalid, or None if valid.
    """
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a business question about your dataset."

    tokens = re.findall(r"[a-zA-Z]+", cleaned.lower())
    if not tokens:
        return "Invalid question: please ask using words related to your dataset (for example: \"Which contract type has the highest churn?\")."

    # Build set of actual dataset column tokens
    col_names = list((profile.get("columns_summary") or {}).keys())
    col_tokens = set()
    for col in col_names:
        # Split camelCase and separators
        parts = re.findall(r"[a-zA-Z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", col).lower())
        col_tokens.update(parts)

    valid_vocab = _DOMAIN_KEYWORDS | col_tokens

    # Reject single gibberish/short inputs that aren't meaningful
    if len(cleaned) < 4 or (len(tokens) == 1 and tokens[0] not in valid_vocab):
        return (
            "That doesn't look like a valid data question. "
            "Try asking something like \"Which contract type has the highest churn?\" or \"Does tenure affect churn?\""
        )

    # Check if majority of long tokens are gibberish
    long_tokens = [t for t in tokens if len(t) >= 5]
    if long_tokens and sum(1 for t in long_tokens if _is_gibberish_token(t)) / len(long_tokens) >= 0.5:
        return (
            "Your question appears to contain unrecognizable text. "
            "Please ask a clear question about your dataset (e.g., \"Which segment has the highest revenue risk?\")."
        )

    # Ensure question has at least one token matching analytics terms or dataset columns
    has_relevant_term = any(t in valid_vocab for t in tokens)
    if not has_relevant_term:
        sample_cols = ", ".join(col_names[:6])
        return (
            "This question doesn't appear to relate to your active dataset. "
            f"Try asking about columns such as: {sample_cols} — "
            "for example: \"Which contract type has the highest churn?\""
        )

    return None


class AnalyzeRequest(BaseModel):
    question: str


class ApiKeyRequest(BaseModel):
    api_key: str = ""


class ExecuteSqlRequest(BaseModel):
    sql: str
    question: str = "Custom SQL Query"


_FORBIDDEN_SQL_PATTERN = (
    "drop ",
    "delete ",
    "insert ",
    "update ",
    "alter ",
    "create ",
    "attach ",
    "detach ",
    "copy ",
    "export ",
    "pragma ",
)


def _is_safe_readonly_sql(sql: str) -> bool:
    stripped = sql.strip().lower()
    if not stripped:
        return False
    if not (stripped.startswith("select") or stripped.startswith("with")):
        return False
    # Block destructive or filesystem-accessing statements
    normalized = f" {stripped.replace(chr(10), ' ').replace(chr(9), ' ')}"
    for kw in _FORBIDDEN_SQL_PATTERN:
        if f" {kw}" in normalized or f";{kw}" in normalized:
            return False
    return True


def _compute_revenue_context(active_df: pd.DataFrame, profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    target_info = profile.get("target_info") or {}
    target_col = target_info.get("column_name") or target_info.get("column")
    pos_val = target_info.get("positive_value", "Yes")
    if not target_col or target_col not in active_df.columns:
        return None

    # Find a monthly charge/revenue column if available
    charge_col = None
    for col in active_df.columns:
        cl = col.lower()
        if "monthly" in cl and ("charge" in cl or "rev" in cl or "bill" in cl or "fee" in cl):
            charge_col = col
            break
    if charge_col is None:
        return None

    churn_mask = active_df[target_col].astype(str).str.strip() == str(pos_val).strip()
    churned_count = int(churn_mask.sum())
    total_count = int(len(active_df))
    monthly_risk = float(pd.to_numeric(active_df.loc[churn_mask, charge_col], errors="coerce").fillna(0).sum())

    if churned_count <= 0 or monthly_risk <= 0:
        return None

    return {
        "charge_column": charge_col,
        "total_customers": total_count,
        "churned_customers": churned_count,
        "monthly_revenue_at_risk": round(monthly_risk, 2),
        "avg_monthly_charge_churned": round(monthly_risk / churned_count, 2),
    }


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/dataset")
def get_dataset():
    return JSONResponse(content=_build_dataset_payload())


@app.post("/api/dataset/sample")
def use_sample_dataset():
    _set_active_dataframe(_load_sample_dataset(), "IBM Telco Churn Sample")
    return JSONResponse(content=_build_dataset_payload())


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    try:
        contents = await file.read()
        raw_df = pd.read_csv(io.BytesIO(contents))
        if raw_df.empty:
            raise HTTPException(status_code=400, detail="The uploaded CSV file is empty.")
        _set_active_dataframe(raw_df, file.filename)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Error parsing CSV: {exc}")
    return JSONResponse(content=_build_dataset_payload())


@app.post("/api/config/api-key")
def set_api_key(payload: ApiKeyRequest):
    key = payload.api_key.strip()
    if key:
        os.environ["GEMINI_API_KEY"] = key
        _state["api_key_source"] = "ui"
    else:
        os.environ.pop("GEMINI_API_KEY", None)
        _state["api_key_source"] = None
    return JSONResponse(content={"llm_status": _get_llm_status()})


@app.post("/api/analyze")
def analyze_data(payload: AnalyzeRequest):
    question = payload.question.strip()
    _ensure_dataset_loaded()
    active_df: pd.DataFrame = _state["active_df"]
    profile: Dict[str, Any] = _state["profile"]

    validation_error = _validate_business_question(question, profile)
    if validation_error:
        raise HTTPException(status_code=400, detail=validation_error)

    try:
        # 1. Plan
        plan = AnalysisPlanner.generate_plan(question, profile)

        # 2. Generate SQL & Execute with self-healing retry
        exec_result = ExecutionEngine.execute_with_retry(
            plan=plan,
            profile=profile,
            df=active_df,
            max_retries=3,
        )

        result_df = exec_result.get("result_df")

        # 3. Validate
        validation_report = ResultValidator.validate(
            result_df=result_df,
            plan=plan,
            source_df=active_df,
            profile=profile,
        )

        # 4. Visualize
        fig = ChartGenerator.create_chart(result_df, plan)
        chart_json = json.loads(fig.to_json()) if fig is not None else None

        # 5. Insight
        insight = InsightGenerator.generate_insight(
            question=question,
            plan=plan,
            result_df=result_df,
            validation_report=validation_report,
        )

        # 6. Recommendation
        recommendation = BusinessRecommender.generate_recommendation(
            question=question,
            plan=plan,
            insight=insight,
            result_df=result_df,
        )

        response_payload = {
            "plan": plan,
            "execution": {
                "status": exec_result.get("status"),
                "executed_code": exec_result.get("executed_code", ""),
                "execution_time_ms": exec_result.get("execution_time_ms", 0),
                "row_count": exec_result.get("row_count", 0),
                "attempts": exec_result.get("attempts", 1),
                "error_history": exec_result.get("error_history", []),
            },
            "result": _df_to_records(result_df),
            "validation": validation_report,
            "chart": chart_json,
            "insight": insight,
            "recommendation": recommendation,
            "revenue_context": _compute_revenue_context(active_df, profile),
            "llm_status": _get_llm_status(),
        }
        return JSONResponse(content=_to_json_safe(response_payload))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis pipeline failed: {exc}")


@app.post("/api/sql/execute")
def execute_custom_sql(payload: ExecuteSqlRequest):
    sql = payload.sql.strip()
    if not _is_safe_readonly_sql(sql):
        raise HTTPException(
            status_code=400,
            detail="Only read-only SELECT / WITH queries against churn_data are allowed.",
        )

    _ensure_dataset_loaded()
    active_df: pd.DataFrame = _state["active_df"]
    profile: Dict[str, Any] = _state["profile"]

    success, result_df, error_msg, elapsed_ms = ExecutionEngine.execute_sql(sql, active_df)
    if not success or result_df is None:
        raise HTTPException(status_code=400, detail=f"SQL Error: {error_msg}")

    # Build a minimal plan tailored to the custom result columns for validation & charting
    cols = list(result_df.columns)
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result_df[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    custom_plan = {
        "business_question": payload.question.strip() or "Custom SQL Query",
        "objective": "User-edited DuckDB SQL query result.",
        "relevant_columns": cols,
        "metrics": num_cols,
        "required_groupings": cat_cols[:1],
        "recommended_visualization": {
            "type": "bar",
            "title": "Custom SQL Query Result",
            "x_axis": cat_cols[0] if cat_cols else (cols[0] if cols else None),
            "y_axis": num_cols[0] if num_cols else None,
        },
    }

    validation_report = ResultValidator.validate(
        result_df=result_df,
        plan=custom_plan,
        source_df=active_df,
        profile=profile,
    )

    fig = ChartGenerator.create_chart(result_df, custom_plan)
    chart_json = json.loads(fig.to_json()) if fig is not None else None

    return JSONResponse(
        content=_to_json_safe(
            {
                "execution": {
                    "status": "SUCCESS",
                    "executed_code": sql,
                    "execution_time_ms": elapsed_ms,
                    "row_count": len(result_df),
                    "attempts": 1,
                },
                "result": _df_to_records(result_df),
                "validation": validation_report,
                "chart": chart_json,
            }
        )
    )


@app.post("/api/predict")
def predict_churn_risk():
    _ensure_dataset_loaded()
    active_df: pd.DataFrame = _state["active_df"]
    profile: Dict[str, Any] = _state["profile"]

    try:
        output = ChurnRiskPredictor.train_and_predict(active_df, profile)
        fig = output.get("drivers_chart")
        chart_json = json.loads(fig.to_json()) if fig is not None else None
        at_risk_df = output.get("at_risk_df")

        return JSONResponse(
            content=_to_json_safe(
                {
                    "model_name": output["model_name"],
                    "target_column": output["target_column"],
                    "positive_value": output["positive_value"],
                    "metrics": output["metrics"],
                    "risk_summary": output["risk_summary"],
                    "top_drivers": output["top_drivers"],
                    "drivers_chart": chart_json,
                    "at_risk": _df_to_records(at_risk_df),
                }
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction pipeline failed: {exc}")
