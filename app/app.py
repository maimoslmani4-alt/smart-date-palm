"""
Smart Date Palm – web app (CPCS 432, Group 1).

A thin interface over the unified program (smartpalm): the user uploads a photo and the app shows
what the A1, A2 and CropRipe models say about it. Run with

    streamlit run app.py

The program folder (the one that holds `smartpalm/`) must be the parent of this folder, and the
group folder with the weights is read from SMARTPALM_ROOT (see Run_SmartPalm_App.ipynb).
"""
import streamlit as st

st.set_page_config(page_title='Smart Date Palm', page_icon='🌴', layout='wide',
                   initial_sidebar_state='expanded')

from ui import style, engine, deck    # noqa: E402  (page config must come first)

style.apply()

pages = deck.pages()
nav = st.navigation(pages, position='hidden')
style.sidebar(engine.status(), pages)
nav.run()
