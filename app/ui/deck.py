"""
The order of the presentation. Every page ends with Previous / Next buttons, so the app can be
used instead of slides: open the first page and press Next.
"""
import streamlit as st

# (file, title, icon) in the order they are presented
ORDER = [
    ('views/overview.py', 'Overview', ':material/home:'),
    ('views/assignment1.py', 'Assignment 1', ':material/filter_1:'),
    ('views/assignment2.py', 'Assignment 2', ':material/filter_2:'),
    ('views/contribution.py', 'Our contribution', ':material/auto_awesome:'),
    ('views/analyze.py', 'Live demo', ':material/photo_camera:'),
    ('views/limitations.py', 'Limitations & future work', ':material/flag:'),
]


def pages():
    return [st.Page(f, title=f'{k + 1}. {t}', icon=i, default=(k == 0)) for k, (f, t, i) in enumerate(ORDER)]


def footer(current):
    """Previous / Next buttons under a page. `current` is the page file, e.g. 'views/overview.py'."""
    files = [f for f, _, _ in ORDER]
    k = files.index(current)
    st.divider()
    left, _, right = st.columns([1, 2, 1])
    if k > 0 and left.button(f'← {ORDER[k - 1][1]}', width='stretch'):
        st.switch_page(files[k - 1])
    if k < len(files) - 1 and right.button(f'{ORDER[k + 1][1]} →', type='primary', width='stretch'):
        st.switch_page(files[k + 1])
