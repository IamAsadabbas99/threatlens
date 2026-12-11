"""ThreatLens analyst-console visual theme."""

from __future__ import annotations

import streamlit as st

COLORS = {
    "background": "#0b1118",
    "surface": "#121c26",
    "surface_raised": "#182431",
    "border": "#263545",
    "text": "#e8eef4",
    "muted": "#8fa2b4",
    "accent": "#64d6c5",
    "blue": "#79aef5",
    "amber": "#e8b86d",
    "red": "#e98484",
    "green": "#80d6a6",
}


def apply_theme() -> None:
    """Apply compact, restrained console styling to native Streamlit widgets."""

    st.markdown(
        f"""
        <style>
          .stApp {{ background: {COLORS['background']}; }}
          [data-testid="stHeader"] {{ background: rgba(11, 17, 24, 0.82); }}
          [data-testid="stSidebar"] {{ background: #0e1720; border-right: 1px solid {COLORS['border']}; }}
          .block-container {{ padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1440px; }}
          h1, h2, h3 {{ letter-spacing: -0.025em; }}
          h1 {{ font-weight: 650; }}
          [data-testid="stMetric"] {{ background: {COLORS['surface']}; border: 1px solid {COLORS['border']}; border-radius: 12px; padding: 1rem 1.1rem; }}
          [data-testid="stMetricLabel"] {{ color: {COLORS['muted']}; }}
          [data-testid="stMetricValue"] {{ color: {COLORS['text']}; }}
          [data-testid="stDataFrame"] {{ border: 1px solid {COLORS['border']}; border-radius: 10px; overflow: hidden; }}
          .tl-eyebrow {{ color: {COLORS['accent']}; font: 600 0.73rem/1.2 ui-monospace, SFMono-Regular, Consolas, monospace; letter-spacing: .12em; text-transform: uppercase; }}
          .tl-subtitle {{ color: {COLORS['muted']}; font-size: 1rem; margin-top: -.5rem; }}
          .tl-rule {{ border: 0; border-top: 1px solid {COLORS['border']}; margin: 1.1rem 0 1.35rem; }}
          .tl-badge {{ display: inline-flex; align-items: center; gap: .45rem; border: 1px solid {COLORS['border']}; border-radius: 999px; padding: .32rem .62rem; color: {COLORS['muted']}; font: 600 .68rem ui-monospace, SFMono-Regular, Consolas, monospace; letter-spacing: .04em; }}
          .tl-badge-dot {{ width: .42rem; height: .42rem; background: {COLORS['accent']}; border-radius: 50%; display: inline-block; }}
          .tl-demo-banner {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: .75rem; background: #19242d; border: 1px solid #665a3b; border-left: 4px solid {COLORS['amber']}; border-radius: 8px; padding: .8rem 1rem; color: {COLORS['text']}; margin: .75rem 0 1rem; }}
          .tl-demo-banner strong {{ color: {COLORS['amber']}; font: 650 .68rem ui-monospace, SFMono-Regular, Consolas, monospace; letter-spacing: .08em; }}
          .tl-footer {{ border-top: 1px solid {COLORS['border']}; margin-top: 2.25rem; padding-top: 1rem; color: {COLORS['muted']}; font-size: .78rem; }}
          .tl-severity {{ display: inline-block; min-width: 4.7rem; text-align: center; padding: .22rem .5rem; border-radius: 999px; font: 650 .7rem ui-monospace, SFMono-Regular, Consolas, monospace; text-transform: uppercase; border: 1px solid currentColor; }}
          .tl-severity-high {{ color: {COLORS['red']}; background: rgba(233, 132, 132, .09); }}
          .tl-severity-medium {{ color: {COLORS['amber']}; background: rgba(232, 184, 109, .09); }}
          .tl-severity-low {{ color: {COLORS['blue']}; background: rgba(121, 174, 245, .09); }}
          .tl-severity-none {{ color: {COLORS['muted']}; background: rgba(143, 162, 180, .07); }}
          @media (max-width: 800px) {{ .block-container {{ padding-left: 1rem; padding-right: 1rem; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )
