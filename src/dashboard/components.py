"""Reusable dashboard presentation components."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import streamlit as st


def page_header(title: str, subtitle: str, eyebrow: str = "THREATLENS · ANALYST CONSOLE") -> None:
    st.markdown(f'<div class="tl-eyebrow">{escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="tl-subtitle">{escape(subtitle)}</p>', unsafe_allow_html=True)


def metric_cards(cards: Sequence[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(cards))
    for column, (label, value, supporting_text) in zip(columns, cards, strict=True):
        with column:
            st.metric(label=label, value=value)
            if supporting_text:
                st.caption(supporting_text)


def severity_badge(severity: str) -> str:
    value = str(severity).strip().lower()
    safe_value = escape(value or "unknown")
    style = value if value in {"high", "medium", "low", "none"} else "none"
    return f'<span class="tl-severity tl-severity-{style}">{safe_value}</span>'


def demo_warning(message: str = "Synthetic benchmark replay · not live network traffic") -> None:
    st.markdown(
        f'<div class="tl-demo-banner" role="note"><strong>DATA NOTE</strong>'
        f"<span>{escape(message)}</span></div>",
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="tl-footer">THREATLENS · Research prototype · Built by Asad Abbas · '
        "Benchmark results are not a production security guarantee.</div>",
        unsafe_allow_html=True,
    )
