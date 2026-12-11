"""ThreatLens model evaluation overview dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import METRICS_PATH
from src.dashboard.components import footer, metric_cards, page_header
from src.dashboard.data import DashboardDataError, load_metrics
from src.dashboard.theme import COLORS, apply_theme

st.set_page_config(
    page_title="ThreatLens · Overview",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_metrics(path: str) -> dict:
    return load_metrics(Path(path))


def _metric(value: float | int | None, percent: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:,.0f}"


def _plot_layout(figure: go.Figure, height: int = 330) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": COLORS["muted"], "family": "Inter, sans-serif", "size": 12},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    figure.update_xaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    figure.update_yaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    return figure


def _confusion_figure(matrix: dict) -> go.Figure:
    values = [
        [matrix.get("tn", 0), matrix.get("fp", 0)],
        [matrix.get("fn", 0), matrix.get("tp", 0)],
    ]
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=["Predicted benign", "Predicted malicious"],
            y=["Actual benign", "Actual malicious"],
            colorscale=[[0, "#172635"], [0.55, "#236f74"], [1, COLORS["accent"]]],
            showscale=False,
            texttemplate="%{z:,.0f}",
            hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>",
        )
    )
    figure.update_layout(title="Test confusion matrix · operating threshold")
    figure.update_yaxes(autorange="reversed")
    return _plot_layout(figure)


def _roc_figure(curve: dict) -> go.Figure:
    figure = go.Figure()
    if curve.get("fpr"):
        figure.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name="XGBoost",
                line={"color": COLORS["accent"], "width": 2.5},
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line={"color": COLORS["muted"], "dash": "dash"},
        )
    )
    figure.update_layout(
        title="ROC curve", xaxis_title="False-positive rate", yaxis_title="True-positive rate"
    )
    return _plot_layout(figure)


def _pr_figure(curve: dict) -> go.Figure:
    figure = go.Figure()
    if curve.get("recall"):
        figure.add_trace(
            go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                mode="lines",
                name="XGBoost",
                line={"color": COLORS["blue"], "width": 2.5},
            )
        )
    figure.update_layout(
        title="Precision–recall curve", xaxis_title="Recall", yaxis_title="Precision"
    )
    return _plot_layout(figure)


def _attack_figure(distribution: dict[str, int]) -> go.Figure:
    families = list(distribution)
    counts = [distribution[name] for name in families]
    figure = go.Figure(
        go.Bar(
            x=families,
            y=counts,
            marker_color=[
                COLORS["accent"] if name == "BENIGN" else COLORS["blue"] for name in families
            ],
            hovertemplate="%{x}: %{y:,} flows<extra></extra>",
        )
    )
    figure.update_layout(
        title="Observed label distribution · cleaned dataset",
        xaxis_title="Attack family",
        yaxis_title="Flows",
    )
    return _plot_layout(figure, height=360)


def main() -> None:
    apply_theme()
    st.sidebar.markdown("<div class='tl-eyebrow'>THREATLENS</div>", unsafe_allow_html=True)
    st.sidebar.title("Network defense")
    st.sidebar.caption("CICIDS2017 · Offline benchmark")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Overview**  · Model evaluation")
    st.sidebar.caption(
        "Alerts, Flow Inspector, and Model Card are available from the page navigation."
    )

    try:
        metrics = _cached_metrics(str(METRICS_PATH))
    except DashboardDataError as exc:
        st.error(f"ThreatLens evaluation metrics are unavailable. {exc}")
        st.info("Run `python -m src.model.train` to generate the model artifacts and reports.")
        return

    dataset = metrics["dataset"]
    binary = metrics["binary_test"]
    threshold = metrics["operating_threshold"]
    page_header(
        "Network threat overview",
        "A transparent benchmark readout for flow-level detection, operating trade-offs, and temporal drift.",
    )
    st.markdown(
        '<span class="tl-badge"><span class="tl-badge-dot"></span>OFFLINE BENCHMARK · NOT LIVE CAPTURE</span>',
        unsafe_allow_html=True,
    )

    metric_cards(
        [
            ("Cleaned flows", _metric(dataset["rows_after_cleaning"]), "CICIDS2017"),
            ("Model features", _metric(dataset["feature_count"]), "after preprocessing"),
            (
                "Malicious recall",
                _metric(binary["recall"], percent=True),
                f"threshold {threshold:.4f}",
            ),
            (
                "Malicious precision",
                _metric(binary["precision"], percent=True),
                f"{binary['false_positives']:,} false positives",
            ),
            ("Inference / flow", f"{metrics['latency_ms']:.2f} ms", "local CPU benchmark"),
        ]
    )

    st.markdown('<hr class="tl-rule">', unsafe_allow_html=True)
    st.subheader("Model comparison")
    st.caption(
        "Validation-set comparison at 0.5; the production XGBoost threshold is selected separately to target 0.95 malicious recall."
    )
    comparison = pd.DataFrame(metrics.get("model_comparison", []))
    if not comparison.empty:
        comparison["operating_threshold"] = comparison["model"].map(
            lambda model: threshold if model == "XGBoost" else 0.5
        )
        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
            column_config={
                "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.3f"),
                "operating_threshold": st.column_config.NumberColumn(
                    "Operating threshold", format="%.4f"
                ),
                "fit_seconds": st.column_config.NumberColumn("Fit time (s)", format="%.1f"),
            },
        )

    st.markdown('<hr class="tl-rule">', unsafe_allow_html=True)
    left, middle, right = st.columns([1.05, 1, 1])
    with left:
        st.plotly_chart(
            _confusion_figure(metrics["confusion_matrices"]["test_at_operating_threshold"]),
            use_container_width=True,
        )
    with middle:
        st.plotly_chart(_roc_figure(metrics["curves"]["roc"]), use_container_width=True)
    with right:
        st.plotly_chart(_pr_figure(metrics["curves"]["precision_recall"]), use_container_width=True)

    st.plotly_chart(_attack_figure(metrics["attack_distribution"]), use_container_width=True)

    temporal = metrics.get("temporal_stress_test")
    if temporal:
        st.markdown('<hr class="tl-rule">', unsafe_allow_html=True)
        st.subheader("Friday temporal generalization stress test")
        temporal_recall = temporal["recall"]
        st.error(
            f"Temporal recall was {_metric(temporal_recall, percent=True)} on 150,000 Friday flows "
            f"at a threshold selected on Monday–Thursday validation. This is far below the "
            f"{temporal['target_recall']:.0%} target and demonstrates substantial dataset/time drift; "
            "the random-split result should not be read as production performance."
        )
        st.caption(
            f"Independent temporal experiment · threshold {temporal['threshold']:.4f} · "
            f"ROC-AUC {temporal['roc_auc']:.3f} · PR-AUC {temporal['pr_auc']:.3f}."
        )

    st.caption(
        f"Evaluation sample: {metrics['split']['test_rows']:,} held-out flows · "
        f"Generated {metrics['generated_at']} · probabilities are benchmark estimates, not incident certainty."
    )
    footer()


main()
