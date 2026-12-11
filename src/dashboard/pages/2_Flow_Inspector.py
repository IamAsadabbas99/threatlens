"""Inspect one synthetic flow and request a live SHAP explanation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ARTIFACTS_DIR, DEFAULT_API_URL, DEMO_FLOWS_PATH
from src.dashboard.api_client import ApiClient, ApiError
from src.dashboard.components import demo_warning, footer, metric_cards, page_header, severity_badge
from src.dashboard.data import DashboardDataError, load_demo_flows
from src.dashboard.theme import COLORS, apply_theme

st.set_page_config(page_title="ThreatLens · Flow Inspector", page_icon="◈", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_demo(path: str) -> pd.DataFrame:
    return load_demo_flows(Path(path))


@st.cache_data(show_spinner=False)
def _cached_feature_names(metadata_path: str) -> list[str]:
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    names = metadata.get("feature_names")
    if not isinstance(names, list) or not names:
        raise ValueError("Model metadata does not contain feature names.")
    return names


apply_theme()
page_header(
    "Flow inspector",
    "Review one synthetic flow, its precomputed decision, and an on-demand local SHAP explanation.",
    "THREATLENS · FLOW INSPECTOR",
)
demo_warning("Synthetic aggregate-derived example · not a packet capture or a live incident")

try:
    flows = _cached_demo(str(DEMO_FLOWS_PATH))
    feature_names = _cached_feature_names(str(Path(ARTIFACTS_DIR) / "model_metadata.json"))
except (DashboardDataError, OSError, json.JSONDecodeError, ValueError) as exc:
    st.error(f"Flow inspection data is unavailable. {exc}")
    st.stop()

selected_index = st.selectbox(
    "Select a flow",
    options=flows.index.tolist(),
    format_func=lambda index: (
        f"{flows.at[index, 'flow_id']}  ·  {flows.at[index, 'attack_family']}  ·  "
        f"risk {flows.at[index, 'risk_score']:.1f}"
    ),
)
row = flows.loc[selected_index]
features = {name: float(row[name]) for name in feature_names}

mitre_text = "No primary MITRE mapping"
if pd.notna(row.get("mitre_technique_id")):
    mitre_text = f"{row.get('mitre_tactic', '—')} · {row['mitre_technique_id']} {row.get('mitre_technique_name', '')}"

metric_cards(
    [
        ("Binary decision", str(row["label"]).upper(), "precomputed synthetic replay"),
        (
            "Malicious probability",
            f"{float(row['probability']):.2%}",
            f"risk score {float(row['risk_score']):.1f} / 100",
        ),
        ("Severity", str(row["severity"]).upper(), "text label; not color alone"),
        ("Attack-family context", str(row["attack_family"]), mitre_text),
    ]
)

if str(row["label"]).upper() == "MALICIOUS":
    st.markdown(severity_badge(str(row["severity"])), unsafe_allow_html=True)

st.caption(
    "Benchmark ground truth is unavailable for generated synthetic flows. In a deployed API, no ground-truth label is supplied."
)

api_url = os.getenv("THREATLENS_API_URL", DEFAULT_API_URL)
if st.button("Request live explanation", type="primary"):
    try:
        with st.spinner("Computing SHAP values from the loaded binary model…"):
            explanation = ApiClient(api_url).explain(features)
        st.session_state["threatlens_explanation"] = explanation
        st.session_state["threatlens_explanation_error"] = None
    except ApiError as exc:
        st.session_state["threatlens_explanation"] = None
        st.session_state["threatlens_explanation_error"] = str(exc)

explanation = st.session_state.get("threatlens_explanation")
explanation_error = st.session_state.get("threatlens_explanation_error")
if explanation_error:
    st.warning(
        f"Live explanation unavailable: {explanation_error} Showing the saved benchmark prediction above. Start or retry the API at {api_url}."
    )
elif explanation is None:
    st.info(
        "The saved prediction is shown above. Select **Request live explanation** to load signed SHAP contributions from the API."
    )
else:
    st.markdown("### Live explanation · binary detector")
    st.caption(
        f"Base log-odds: {explanation['base_value']:+.4f} · "
        f"Operating threshold: {explanation['operating_threshold']:.4f}"
    )
    contributions = explanation.get("contributions", [])[:5]
    if contributions:
        chart = pd.DataFrame(contributions)
        colors = [COLORS["red"] if value > 0 else COLORS["accent"] for value in chart["shap_value"]]
        figure = go.Figure(
            go.Bar(
                x=chart["shap_value"],
                y=chart["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{value:+.3f}" for value in chart["shap_value"]],
                textposition="outside",
                customdata=chart["value"],
                hovertemplate="%{y}<br>SHAP: %{x:+.4f}<br>Input: %{customdata}<extra></extra>",
            )
        )
        figure.update_layout(
            title="Top five impacts on attack log-odds",
            xaxis_title="SHAP contribution · log-odds",
            yaxis_title="",
            yaxis={"autorange": "reversed"},
            height=360,
            margin={"l": 10, "r": 36, "t": 50, "b": 20},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": COLORS["muted"]},
        )
        st.plotly_chart(figure, use_container_width=True)
    st.info(
        "SHAP values are in log-odds and do not sum to the displayed probability. They describe model behavior, not causality."
    )

st.markdown("### Flow feature values")
st.dataframe(
    pd.DataFrame({"Feature": feature_names, "Value": [features[name] for name in feature_names]}),
    use_container_width=True,
    hide_index=True,
    height=420,
)
footer()
