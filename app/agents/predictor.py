"""
Churn Risk Predictor Module (Predictive ML).
Trains a dynamic, leakage-free scikit-learn Logistic Regression pipeline
on any uploaded churn dataset to evaluate model performance, surface top
churn drivers, and score active customers by churn risk probability.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _detect_id_column(df: pd.DataFrame, target_col: str) -> Optional[str]:
    """Finds a likely customer identifier column for display purposes."""
    for col in df.columns:
        if col == target_col:
            continue
        cl = col.lower().replace("_", "").replace("-", "").replace(" ", "")
        if cl in ("customerid", "custid", "userid", "accountid", "id"):
            return col
    return None


def _is_high_cardinality_id(series: pd.Series, total_rows: int) -> bool:
    """Identifies string/object columns that behave like unique row identifiers."""
    if total_rows <= 0:
        return False
    if pd.api.types.is_numeric_dtype(series):
        return False
    return (series.nunique(dropna=True) / total_rows) >= 0.9


def _clean_feature_name(raw_name: str, num_cols: List[str], cat_cols: List[str]) -> str:
    """Converts ColumnTransformer feature names into clean business labels."""
    if raw_name.startswith("num__"):
        return raw_name[5:]
    if raw_name.startswith("cat__"):
        remainder = raw_name[5:]
        for col in sorted(cat_cols, key=len, reverse=True):
            prefix = f"{col}_"
            if remainder.startswith(prefix):
                val = remainder[len(prefix) :]
                return f"{col} = {val}"
        return remainder
    return raw_name


def _select_display_columns(df: pd.DataFrame, target_col: str, id_col: Optional[str]) -> List[str]:
    """Selects up to 5 helpful context columns to display in the at-risk table."""
    priority_hints = ["contract", "plan", "tenure", "monthly", "support", "internet", "region", "payment"]
    chosen: List[str] = []
    if id_col and id_col in df.columns:
        chosen.append(id_col)

    for hint in priority_hints:
        for col in df.columns:
            if col in chosen or col == target_col:
                continue
            if hint in col.lower():
                chosen.append(col)
                break
        if len(chosen) >= 5:
            break

    if len(chosen) < 4:
        for col in df.columns:
            if col not in chosen and col != target_col:
                chosen.append(col)
            if len(chosen) >= 4:
                break

    return chosen


def _build_drivers_chart(drivers: List[Dict[str, Any]]) -> go.Figure:
    """Creates a horizontal Plotly bar chart showing top positive/negative churn drivers."""
    # Reverse so the strongest driver appears at the top
    ordered = list(reversed(drivers))
    labels = [d["feature"] for d in ordered]
    values = [d["impact"] for d in ordered]
    colors = ["#df1b41" if v > 0 else "#0b875b" for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                hovertemplate="<b>%{y}</b><br>Log-odds impact: %{x:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Top Factors Driving Churn Risk (Logistic Regression Coefficients)", x=0.01),
        xaxis_title="Impact on Churn Risk  ← Reduces Risk   |   Increases Risk →",
        yaxis_title="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f7f9fc",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", color="#0a2540", size=12),
        margin=dict(l=180, r=30, t=55, b=45),
        height=max(360, len(drivers) * 32 + 95),
        xaxis=dict(zeroline=True, zerolinecolor="#94a3b8", zerolinewidth=1.5, gridcolor="#e3e8ee"),
        yaxis=dict(showgrid=False),
    )
    return fig


class ChurnRiskPredictor:
    """Trains a churn probability model and scores active customers."""

    @classmethod
    def train_and_predict(
        cls,
        df: pd.DataFrame,
        profile: Dict[str, Any],
        top_n_customers: int = 15,
        top_n_drivers: int = 12,
    ) -> Dict[str, Any]:
        """
        Trains a leakage-free Logistic Regression pipeline on `df` and returns
        metrics, top churn drivers, risk distribution, and top at-risk customers.
        """
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        target_info = profile.get("target_info") or {}
        target_col = target_info.get("column_name") or target_info.get("column")
        pos_val = target_info.get("positive_value", "Yes")

        if not target_col or target_col not in df.columns:
            raise ValueError("No binary Churn target column detected in this dataset.")

        y = (df[target_col].astype(str).str.strip() == str(pos_val).strip()).astype(int)
        if y.nunique() < 2:
            raise ValueError("Target column must contain both churned and active customers to train a model.")
        if len(df) < 20:
            raise ValueError("Dataset needs at least 20 rows to train and evaluate a churn model.")

        min_class_count = int(y.value_counts().min())
        if min_class_count < 2:
            raise ValueError("Each churn class needs at least 2 rows for stratified train/test splitting.")

        id_col = _detect_id_column(df, target_col)
        drop_cols = {target_col}
        if id_col:
            drop_cols.add(id_col)

        feature_cols: List[str] = []
        for col in df.columns:
            if col in drop_cols:
                continue
            if _is_high_cardinality_id(df[col], len(df)):
                continue
            # Skip columns that are completely null
            if df[col].isna().all():
                continue
            feature_cols.append(col)

        if not feature_cols:
            raise ValueError("No usable feature columns found after dropping identifiers.")

        X = df[feature_cols].copy()
        num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
        cat_cols = [c for c in feature_cols if c not in num_cols]

        transformers: List[Tuple[str, Any, List[str]]] = []
        if num_cols:
            num_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", num_pipe, num_cols))

        if cat_cols:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
            transformers.append(("cat", cat_pipe, cat_cols))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 3),
            "accuracy_pct": round(float(accuracy_score(y_test, y_pred) * 100), 1),
            "precision_pct": round(float(precision_score(y_test, y_pred, zero_division=0) * 100), 1),
            "recall_pct": round(float(recall_score(y_test, y_pred, zero_division=0) * 100), 1),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features_used": int(len(feature_cols)),
        }

        # Extract top drivers from fitted Logistic Regression coefficients
        raw_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        coefs = pipeline.named_steps["model"].coef_[0]
        driver_pairs = sorted(
            [
                {
                    "feature": _clean_feature_name(str(name), num_cols, cat_cols),
                    "impact": round(float(coef), 3),
                    "direction": "Increases risk" if coef > 0 else "Reduces risk",
                }
                for name, coef in zip(raw_names, coefs)
            ],
            key=lambda d: abs(d["impact"]),
            reverse=True,
        )[:top_n_drivers]

        drivers_fig = _build_drivers_chart(driver_pairs)

        # Score active (non-churned) customers
        active_mask = y == 0
        active_indices = df.index[active_mask]
        if len(active_indices) > 0:
            active_probs = pipeline.predict_proba(X.loc[active_indices])[:, 1]
        else:
            active_probs = np.array([])

        high_count = int((active_probs >= 0.70).sum())
        med_count = int(((active_probs >= 0.40) & (active_probs < 0.70)).sum())
        low_count = int((active_probs < 0.40).sum())

        display_cols = _select_display_columns(df, target_col, id_col)
        scored_df = df.loc[active_indices, display_cols].copy()
        scored_df["Churn Risk %"] = np.round(active_probs * 100, 1)
        scored_df["Risk Tier"] = np.where(
            active_probs >= 0.70,
            "High",
            np.where(active_probs >= 0.40, "Medium", "Low"),
        )
        scored_df = scored_df.sort_values("Churn Risk %", ascending=False).head(top_n_customers)

        return {
            "model_name": "Logistic Regression (Balanced)",
            "target_column": target_col,
            "positive_value": pos_val,
            "metrics": metrics,
            "risk_summary": {
                "active_customers": int(len(active_indices)),
                "high_risk": high_count,
                "medium_risk": med_count,
                "low_risk": low_count,
            },
            "top_drivers": driver_pairs,
            "drivers_chart": drivers_fig,
            "at_risk_df": scored_df.reset_index(drop=True),
        }
