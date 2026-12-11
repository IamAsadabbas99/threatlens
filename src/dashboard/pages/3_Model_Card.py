"""Model documentation and evaluation limitations."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import METRICS_PATH, MODEL_CARD_PATH
from src.dashboard.components import demo_warning, footer, page_header
from src.dashboard.data import DashboardDataError, load_metrics
from src.dashboard.theme import apply_theme

st.set_page_config(page_title="ThreatLens · Model Card", page_icon="◈", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_metrics(path: str) -> dict:
    return load_metrics(Path(path))


def _fallback_card(metrics: dict) -> str:
    binary = metrics["binary_test"]
    temporal = metrics.get("temporal_stress_test") or {}
    return f"""# ThreatLens Model Card

**Author:** Asad Abbas  
**Model version:** `{metrics['model_version']}`

## Intended use

Educational evaluation and analyst triage of CICIDS2017-style network-flow records. This is a research prototype, not an autonomous blocking system.

## Evaluation

- Random held-out malicious recall: **{binary['recall']:.3f}**
- Random held-out precision: **{binary['precision']:.3f}**
- Random held-out macro F1: **{binary['macro_f1']:.3f}**
- Operating threshold: **{metrics['operating_threshold']:.4f}**
- Friday temporal recall: **{temporal.get('recall', float('nan')):.3f}**

## Data and provenance

CICIDS2017 MachineLearningCSV public research benchmark; {metrics['dataset']['rows_loaded']:,} source rows. Raw data is not included. Alert examples are synthetic and generated from aggregate feature quantiles, not copied rows.

## Limitations and safeguards

CICIDS2017 is an older controlled lab dataset. Random split metrics do not establish production performance; Friday generalization is weak. Rare families have very limited support. The model must not be used as the sole basis for blocking, attribution, or disciplinary action. SHAP describes model contributions, not causality.

## Citation

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.” ICISSP 2018.
"""


apply_theme()
page_header(
    "Model card",
    "Purpose, provenance, evaluation protocol, and limitations for responsible interpretation.",
    "THREATLENS · MODEL CARD",
)
demo_warning("A benchmark score is not a guarantee of production detection performance.")

try:
    metrics = _cached_metrics(str(METRICS_PATH))
except DashboardDataError as exc:
    st.error(f"The model report is unavailable. {exc}")
    st.stop()

path = Path(MODEL_CARD_PATH)
if path.is_file():
    model_card = path.read_text(encoding="utf-8")
else:
    model_card = _fallback_card(metrics)
    st.info(
        "Generated model-card markdown is missing; showing the built-in summary from committed evaluation metrics."
    )

left, right = st.columns([1.4, 1])
with left:
    st.markdown(model_card)
with right:
    st.markdown("### Evaluation snapshot")
    st.metric("Random held-out recall", f"{metrics['binary_test']['recall']:.2%}")
    st.metric("Random held-out precision", f"{metrics['binary_test']['precision']:.2%}")
    st.metric("Temporal Friday recall", f"{metrics['temporal_stress_test']['recall']:.2%}")
    st.caption(
        f"Threshold {metrics['operating_threshold']:.4f} · version {metrics['model_version']}"
    )
    st.markdown("### Data disclosure")
    st.write(
        "CICIDS2017 is not redistributed. The 500 dashboard examples are synthetic flows derived from per-family aggregate quantiles."
    )
    st.markdown("### Intended-use boundary")
    st.write(
        "Use for education, offline evaluation, and analyst triage only. Do not autonomously block, attribute, or take disciplinary action from these outputs."
    )

footer()
