"""Page styling and the sidebar shared by all pages."""
import streamlit as st

GREEN = '#2F6B4F'
DATE = '#8A4B2A'
SAND = '#F1EBE1'
INK = '#1F2A24'
MUTED = '#6B7068'

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ border-right: 1px solid #E6DED1; }}

/* page header */
.sp-hero {{ padding: 0.2rem 0 1.2rem 0; border-bottom: 1px solid #E6DED1; margin-bottom: 1.4rem; }}
.sp-hero .eyebrow {{ color: {DATE}; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em;
                    text-transform: uppercase; }}
.sp-hero h1 {{ font-size: 2.05rem; margin: 0.15rem 0 0.35rem 0; padding: 0; }}
.sp-hero p {{ color: {MUTED}; margin: 0; font-size: 1rem; max-width: 760px; }}

/* small section label above a block */
.sp-label {{ color: {MUTED}; font-size: 0.76rem; font-weight: 600; letter-spacing: 0.07em;
            text-transform: uppercase; margin: 0 0 0.35rem 0; }}

/* main answer of a card */
.sp-answer {{ font-size: 1.75rem; font-weight: 700; color: {INK}; line-height: 1.15; margin: 0.1rem 0; }}
.sp-sub {{ color: {MUTED}; font-size: 0.86rem; margin-bottom: 0.7rem; }}

/* probability bars */
.sp-bar {{ display: grid; grid-template-columns: 9.5rem 1fr 3.2rem; align-items: center;
          gap: 0.6rem; margin: 0.28rem 0; font-size: 0.86rem; }}
.sp-bar .track {{ background: {SAND}; border-radius: 999px; height: 0.55rem; overflow: hidden; }}
.sp-bar .fill {{ background: #B9C9BE; height: 100%; border-radius: 999px; }}
.sp-bar.top .fill {{ background: {GREEN}; }}
.sp-bar.top .name {{ font-weight: 600; }}
.sp-bar .pct {{ text-align: right; color: {MUTED}; font-variant-numeric: tabular-nums; }}

/* tags */
.sp-pill {{ display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.74rem;
           font-weight: 600; margin-right: 0.3rem; background: {SAND}; color: {INK}; }}
.sp-pill.green {{ background: #DDEBE2; color: {GREEN}; }}
.sp-pill.date {{ background: #F3E1D6; color: {DATE}; }}

/* colour legend for segmentation */
.sp-legend span {{ display: inline-flex; align-items: center; margin-right: 1rem; font-size: 0.85rem; }}
.sp-legend i {{ width: 0.8rem; height: 0.8rem; border-radius: 3px; margin-right: 0.35rem; display: inline-block; }}

.sp-foot {{ color: {MUTED}; font-size: 0.8rem; margin-top: 0.4rem; }}
[data-testid="stMetricValue"] {{ font-size: 1.6rem; }}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar(info, pages):
    with st.sidebar:
        st.markdown('### 🌴 Smart Date Palm')
        st.caption('CPCS 432 · Artificial Intelligence II · Group 1')
        for page in pages:
            st.page_link(page)
        st.divider()
        if not info['found']:
            st.error('Group folder not found. Mount Google Drive or set SMARTPALM_ROOT.')
        elif info['available'] < info['total']:
            st.warning(f"{info['available']} of {info['total']} models found.")
        else:
            st.caption(f"All {info['total']} models loaded from the group folder.")
        st.caption('Alhanouf · Mai · Rahaf · Jana')
