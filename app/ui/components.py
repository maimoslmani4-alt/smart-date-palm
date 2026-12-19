"""Small building blocks the pages are made of."""
import html

import streamlit as st

from .style import GREEN, DATE

SEG_LEGEND = [('Spikelets', 'rgb(255,140,0)'), ('Rachis', 'rgb(0,120,255)')]


def hero(eyebrow, title, text=None):
    sub = f'<p>{text}</p>' if text else ''
    st.markdown(f'<div class="sp-hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>{sub}</div>',
                unsafe_allow_html=True)


def label(text):
    st.markdown(f'<div class="sp-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def answer(text, sub=None):
    st.markdown(f'<div class="sp-answer">{html.escape(text)}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="sp-sub">{sub}</div>', unsafe_allow_html=True)


def pills(*items):
    """items: (text, colour) with colour in '', 'green', 'date'."""
    st.markdown(''.join(f'<span class="sp-pill {c}">{html.escape(t)}</span>' for t, c in items),
                unsafe_allow_html=True)


def prob_bars(probs):
    """Class probabilities, highest first, the top one highlighted."""
    rows = sorted(probs.items(), key=lambda kv: -kv[1])
    out = []
    for k, (name, p) in enumerate(rows):
        out.append(f'<div class="sp-bar {"top" if k == 0 else ""}"><span class="name">{html.escape(name)}</span>'
                   f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'
                   f'<span class="pct">{p * 100:.1f}%</span></div>')
    st.markdown(''.join(out), unsafe_allow_html=True)


def seg_legend(percent=None):
    parts = []
    for name, rgb in SEG_LEGEND:
        val = f' · {percent[name.lower()]:.1f}% of the image' if percent else ''
        parts.append(f'<span><i style="background:{rgb}"></i>{name}{val}</span>')
    st.markdown(f'<div class="sp-legend">{"".join(parts)}</div>', unsafe_allow_html=True)


def model_line(row):
    """Who made the model and how long it took, under every result."""
    t = f" · {row['time_ms']:.0f} ms" if row.get('time_ms') is not None else ''
    st.markdown(f'<div class="sp-foot">{html.escape(row["method"])} — {html.escape(row["source"])}'
                f' ({html.escape(row["member"])}){t}</div>', unsafe_allow_html=True)


def source_colour(source):
    return 'green' if source in ('CropRipe', 'Modified ResNet50') else ('date' if source == 'A2' else '')


__all__ = ['hero', 'label', 'answer', 'pills', 'prob_bars', 'seg_legend', 'model_line', 'GREEN', 'DATE']
