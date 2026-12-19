"""Page 6: what the results do not show yet, and what we would do next."""
import streamlit as st

from ui import components as ui
from ui import deck

ui.hero('Limitations & future work', 'What we would check before trusting it in a farm')

left, right = st.columns(2, gap='large')
with left, st.container(border=True):
    ui.label('Limitations')
    st.markdown(
        '- **Small gain over ResNet50.** The final system beats the plain ResNet50 by 1.5 F1 points '
        '(McNemar p = 0.001): significant, but small.\n'
        '- **Low-resolution photos.** KSU photos are 224 × 224, so a small bunch becomes a blurry crop.\n'
        '- **Fixed design numbers.** 16 bins, 32 units and w = 0.55 were set once (w on out-of-fold data); '
        'other values were not searched.')
with right, st.container(border=True):
    ui.label('Future work')
    st.markdown(
        '- Train and test on **higher-resolution** bunch photos, where the crop keeps its detail.\n'
        '- **Search** the histogram size, branch width and fusion weight with nested CV.\n'
        '- **One model for all tasks**: a shared backbone with detection, variety and maturity heads.\n'
        '- Test on photos from **other farms and phones**, and run the model on a phone in the field.')

deck.footer('views/limitations.py')
