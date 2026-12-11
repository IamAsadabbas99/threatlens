"""Filter and export the synthetic benchmark alert replay."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import DEMO_FLOWS_PATH
from src.dashboard.components import demo_warning, footer, metric_cards, page_header
from src.dashboard.data import DashboardDataError, filter_alerts, load_demo_flows
from src.dashboard.theme import apply_theme

st.set_page_config(page_title="ThreatLens · Alerts", page_icon="◈", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_demo(path: str) -> pd.DataFrame:
    return load_demo_flows(Path(path))


apply_theme()
page_header(
    "Alert queue",
    "Explore model-scored synthetic flows with family, severity, risk, and destination-port filters.",
    "THREATLENS · ALERTS",
)

demo_warning(
    "Benchmark replay · 500 synthetic flows derived from aggregate CICIDS2017 quantiles · not live capture"
)

try:
    flows = _cached_demo(str(DEMO_FLOWS_PATH))
except DashboardDataError as exc:
    st.error(f"Synthetic alert data is unavailable. {exc}")
    st.stop()

malicious_only = st.toggle("Malicious predictions only", value=True)
base = flows[flows["label"].astype(str).str.upper() == "MALICIOUS"] if malicious_only else flows

numeric_ports = pd.to_numeric(base.get("Destination Port"), errors="coerce")
port_values = (
    sorted(numeric_ports.dropna().astype(int).unique().tolist())
    if numeric_ports is not None
    else []
)
port_choices: list[int | None] = [None, *port_values]

filter_columns = st.columns([1.2, 1.0, 1.2, 1.0])
with filter_columns[0]:
    families = sorted(base["attack_family"].dropna().astype(str).unique().tolist())
    selected_families = st.multiselect("Attack family", families, default=families)
with filter_columns[1]:
    severity_choices = [
        value
        for value in ["high", "medium", "low", "none"]
        if value in set(base["severity"].astype(str))
    ]
    selected_severities = st.multiselect("Severity", severity_choices, default=severity_choices)
with filter_columns[2]:
    minimum_risk = st.slider(
        "Minimum risk score", min_value=0.0, max_value=100.0, value=0.0, step=5.0
    )
with filter_columns[3]:
    selected_port = st.selectbox(
        "Destination port",
        options=port_choices,
        format_func=lambda value: "Any port" if value is None else str(value),
    )

try:
    filtered = filter_alerts(
        base,
        families=selected_families,
        severities=selected_severities,
        min_risk=minimum_risk,
        destination_port=selected_port,
    )
except DashboardDataError as exc:
    st.error(f"Filters could not be applied. {exc}")
    st.stop()

filtered = filtered.sort_values("risk_score", ascending=False, kind="stable")
metric_cards(
    [
        ("Matching alerts", f"{len(filtered):,}", "after active filters"),
        (
            "High severity",
            f"{int((filtered['severity'] == 'high').sum()):,}",
            "explicit severity label",
        ),
        (
            "Median risk",
            f"{filtered['risk_score'].median():.1f}" if not filtered.empty else "—",
            "0–100 probability scale",
        ),
    ]
)

st.markdown("### Prioritized flows")
if filtered.empty:
    st.info(
        "No flows match the current filters. Widen the family, severity, risk, or port selection."
    )
else:
    preferred_columns = [
        "flow_id",
        "label",
        "risk_score",
        "severity",
        "attack_family",
        "attack_family_confidence",
        "Destination Port",
        "mitre_tactic",
        "mitre_technique_id",
        "mitre_technique_name",
    ]
    display_columns = [column for column in preferred_columns if column in filtered.columns]
    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True,
        height=430,
        column_config={
            "flow_id": st.column_config.TextColumn("Flow ID"),
            "risk_score": st.column_config.NumberColumn("Risk", format="%.1f / 100"),
            "attack_family_confidence": st.column_config.NumberColumn(
                "Family confidence", format="%.1%"
            ),
            "Destination Port": st.column_config.NumberColumn("Destination port", format="%d"),
        },
    )
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered flows as CSV",
        data=csv,
        file_name="threatlens_synthetic_alerts.csv",
        mime="text/csv",
        type="secondary",
    )

st.caption(
    "A malicious label is determined by the binary model threshold; family and MITRE labels are triage context."
)
footer()
