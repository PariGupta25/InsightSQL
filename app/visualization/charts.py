"""
Visualization Generator Module.
Generates professional, publication-quality interactive Plotly charts
tailored to the business question, validated execution results, and plan.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional

# Professional Business Color Palette
PRIMARY_COLOR = "#2563eb"     # Royal Blue
SECONDARY_COLOR = "#0ea5e9"   # Sky Blue
CHURN_CORAL = "#ef4444"       # Signal Red/Coral
ACCENT_AMBER = "#f59e0b"      # Amber
SUCCESS_GREEN = "#10b981"     # Emerald
PALETTE = ["#2563eb", "#ef4444", "#0ea5e9", "#f59e0b", "#8b5cf6", "#10b981"]

CHART_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(248, 250, 252, 0.8)",
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif", size=13, color="#1e293b"),
    margin=dict(l=40, r=30, t=50, b=40),
    hoverlabel=dict(bgcolor="#0f172a", font_size=13, font_family="Inter, sans-serif"),
    xaxis=dict(showgrid=False, linecolor="#cbd5e1", tickfont=dict(size=12)),
    yaxis=dict(showgrid=True, gridcolor="#e2e8f0", linecolor="#cbd5e1", tickfont=dict(size=12)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

class ChartGenerator:
    """Creates Plotly charts based on plan recommendations and validated data."""

    @classmethod
    def create_chart(cls, df: pd.DataFrame, plan: Dict[str, Any]) -> Optional[go.Figure]:
        """
        Builds the appropriate Plotly figure for the validated DataFrame.
        """
        if df is None or df.empty:
            return None

        viz_plan = plan.get("recommended_visualization", {})
        chart_type = viz_plan.get("type", "bar")
        title = viz_plan.get("title", "Analysis Result")
        x_col = viz_plan.get("x_axis")
        y_col = viz_plan.get("y_axis")
        color_col = viz_plan.get("color")

        # Resolve columns to actual dataframe columns (case-insensitively if needed)
        cols_lower = {c.lower(): c for c in df.columns}
        if x_col and x_col.lower() in cols_lower:
            x_col = cols_lower[x_col.lower()]
        else:
            x_col = None

        if y_col and y_col.lower() in cols_lower:
            y_col = cols_lower[y_col.lower()]
        else:
            y_col = None

        if color_col and color_col.lower() in cols_lower:
            color_col = cols_lower[color_col.lower()]
        else:
            color_col = None

        # Automatic fallback column inference if plan values don't match
        if not x_col or not y_col:
            x_col, y_col, color_col, chart_type = cls._infer_chart_columns(df)

        try:
            if chart_type in ["grouped_bar", "bar"] and color_col and color_col in df.columns:
                fig = cls._create_grouped_bar(df, x_col, y_col, color_col, title)
            elif chart_type == "line":
                fig = cls._create_line_chart(df, x_col, y_col, color_col, title)
            elif chart_type == "donut" or chart_type == "pie":
                fig = cls._create_donut_chart(df, x_col, y_col, title)
            else:
                # Default to clean single-dimension bar
                fig = cls._create_bar_chart(df, x_col, y_col, title)

            fig.update_layout(**CHART_LAYOUT_DEFAULTS)
            return fig

        except Exception as e:
            # Fallback to basic bar chart if complex render fails
            print(f"[Warning] Chart generation failed: {e}. Using generic bar.")
            return cls._create_generic_fallback(df, title)

    @classmethod
    def _create_bar_chart(cls, df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
        """Generates a styled bar chart with clean data labels."""
        is_pct = "pct" in y_col.lower() or "rate" in y_col.lower()
        is_curr = "revenue" in y_col.lower() or "charge" in y_col.lower() or "cost" in y_col.lower()

        # Format bar text labels
        if is_pct:
            text_labels = [f"{v:.1f}%" if pd.notna(v) else "" for v in df[y_col]]
            hover_template = f"<b>%{{x}}</b><br>{y_col}: <b>%{{y:.2f}}%</b><extra></extra>"
            y_title = f"{y_col.replace('_', ' ').title()} (%)"
        elif is_curr:
            text_labels = [f"${v:,.0f}" if pd.notna(v) else "" for v in df[y_col]]
            hover_template = f"<b>%{{x}}</b><br>{y_col}: <b>$%{{y:,.2f}}</b><extra></extra>"
            y_title = f"{y_col.replace('_', ' ').title()} ($)"
        else:
            text_labels = [f"{int(v):,}" if pd.notna(v) else "" for v in df[y_col]]
            hover_template = f"<b>%{{x}}</b><br>{y_col}: <b>%{{y:,.0f}}</b><extra></extra>"
            y_title = y_col.replace('_', ' ').title()

        fig = go.Figure(data=[
            go.Bar(
                x=df[x_col],
                y=df[y_col],
                text=text_labels,
                textposition="outside",
                textfont=dict(size=12, color="#1e293b", family="Inter, sans-serif"),
                marker=dict(
                    color=CHURN_CORAL if is_pct or "risk" in y_col.lower() else PRIMARY_COLOR,
                    line=dict(color="#ffffff", width=1.5),
                    cornerradius=4
                ),
                hovertemplate=hover_template
            )
        ])

        fig.update_layout(
            title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#0f172a"), x=0.01),
            xaxis_title=x_col.replace("_", " ").title(),
            yaxis_title=y_title
        )
        return fig

    @classmethod
    def _create_grouped_bar(cls, df: pd.DataFrame, x_col: str, y_col: str, color_col: str, title: str) -> go.Figure:
        """Generates a grouped side-by-side bar chart."""
        is_pct = "pct" in y_col.lower() or "rate" in y_col.lower()
        is_curr = "revenue" in y_col.lower() or "charge" in y_col.lower()
        
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            barmode="group",
            color_discrete_sequence=PALETTE,
            title=f"<b>{title}</b>"
        )
        
        y_title = f"{y_col.replace('_', ' ').title()} (%)" if is_pct else (f"{y_col.replace('_', ' ').title()} ($)" if is_curr else y_col.replace('_', ' ').title())
        fig.update_layout(
            xaxis_title=x_col.replace("_", " ").title(),
            yaxis_title=y_title,
            title_font=dict(size=15, color="#0f172a"),
            legend_title_text=color_col.replace("_", " ").title()
        )
        return fig

    @classmethod
    def _create_line_chart(cls, df: pd.DataFrame, x_col: str, y_col: str, color_col: Optional[str], title: str) -> go.Figure:
        """Generates a clean trend/line chart."""
        fig = px.line(
            df,
            x=x_col,
            y=y_col,
            color=color_col if color_col in df.columns else None,
            markers=True,
            color_discrete_sequence=PALETTE,
            title=f"<b>{title}</b>"
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=8))
        fig.update_layout(
            xaxis_title=x_col.replace("_", " ").title(),
            yaxis_title=y_col.replace("_", " ").title(),
            title_font=dict(size=15, color="#0f172a")
        )
        return fig

    @classmethod
    def _create_donut_chart(cls, df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
        """Generates a donut chart for composition."""
        fig = go.Figure(data=[
            go.Pie(
                labels=df[x_col],
                values=df[y_col],
                hole=0.45,
                marker=dict(colors=PALETTE),
                textinfo="label+percent"
            )
        ])
        fig.update_layout(
            title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#0f172a")),
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.05)
        )
        return fig

    @classmethod
    def _infer_chart_columns(cls, df: pd.DataFrame) -> tuple:
        """Infers logical x, y, and grouping columns when plan keys are missing."""
        cat_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "category" or df[c].nunique() < 10]
        num_cols = [c for c in df.columns if c not in cat_cols and pd.api.types.is_numeric_dtype(df[c])]

        x_col = cat_cols[0] if cat_cols else df.columns[0]
        
        # Look for churn rate first
        rate_col = next((c for c in num_cols if "rate" in c.lower() or "pct" in c.lower()), None)
        if rate_col:
            y_col = rate_col
        elif num_cols:
            y_col = num_cols[0]
        else:
            y_col = df.columns[-1]

        color_col = cat_cols[1] if len(cat_cols) > 1 else None
        chart_type = "grouped_bar" if color_col else "bar"

        return x_col, y_col, color_col, chart_type

    @classmethod
    def _create_generic_fallback(cls, df: pd.DataFrame, title: str) -> go.Figure:
        """Safe fallback that renders whatever is in df."""
        first_col = df.columns[0]
        second_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
        fig = px.bar(df, x=first_col, y=second_col, title=f"<b>{title}</b>")
        fig.update_layout(**CHART_LAYOUT_DEFAULTS)
        return fig
