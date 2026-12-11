"""ThreatLens Streamlit multipage entrypoint."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="ThreatLens",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(
        "pages/1_Alerts.py",
        title="Alerts",
        icon=":material/notifications_active:",
        url_path="Alerts",
    ),
    st.Page(
        "pages/2_Flow_Inspector.py",
        title="Flow Inspector",
        icon=":material/search_insights:",
        url_path="Flow_Inspector",
    ),
    st.Page(
        "pages/3_Model_Card.py",
        title="Model Card",
        icon=":material/description:",
        url_path="Model_Card",
    ),
]

selected_page = st.navigation(pages)
selected_page.run()
