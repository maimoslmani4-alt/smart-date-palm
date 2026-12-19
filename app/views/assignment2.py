"""Page 3: Assignment 2, the group comparison first, then one tab per member."""
import altair as alt
import pandas as pd
import streamlit as st

from ui import components as ui
from ui import deck
from ui import results_data as R
from ui.style import GREEN

ui.hero('Assignment 2', 'Transfer learning, detection and segmentation')

with st.container(border=True):
    ui.label('Three stages of the classification models')
    a, b, c = st.columns(3)
    a.markdown('**Transfer learning**  \nThe ImageNet backbone is frozen; only a new head is trained.')
    b.markdown('**Fine-tuning**  \nThe last blocks of the backbone are unfrozen and trained with a small learning rate.')
    c.markdown('**Improved**  \nRegularisation (dropout, callbacks) and 5-fold cross-validation.')


def bars(df, x, y, domain, title):
    """Horizontal bars, best one highlighted. Columns are renamed first: Altair reads '.' and ':' in a
    field name as nesting and type, and 'mAP@0.5' has both."""
    d = pd.DataFrame({'name': df[y], 'value': df[x]})
    best = d['value'].max()
    chart = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('value:Q', scale=alt.Scale(domain=domain, clamp=True), title=title),
        y=alt.Y('name:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition(f'datum.value == {best}', alt.value(GREEN), alt.value('#B9C9BE')),
        tooltip=[alt.Tooltip('name:N', title='Model'), alt.Tooltip('value:Q', title=x, format='.3f')],
    ).properties(height=170)
    st.altair_chart(chart, width='stretch')


cls = pd.DataFrame([(f"{v['cls'][0]} ({m})", v['cls'][1][2][1]) for m, v in R.A2.items()],
                   columns=['Model', 'Test accuracy'])
c1, c2, c3 = st.columns(3, gap='large')
with c1:
    ui.label('Variety · improved model, accuracy')
    bars(cls, 'Test accuracy', 'Model', [0.7, 0.92], 'Test accuracy (38 photos)')
with c2:
    ui.label('Detection · mAP@0.5')
    bars(R.DETECTION.assign(Name=lambda d: d['Model'] + ' (' + d['Member'] + ')'),
         'mAP@0.5', 'Name', [0.85, 0.96], 'mAP@0.5 (230 photos)')
with c3:
    ui.label('Segmentation · mIoU')
    bars(R.SEGMENTATION.assign(Name=lambda d: d['Model'] + ' (' + d['Member'] + ')'),
         'mIoU', 'Name', [0.45, 0.65], 'mIoU (22 photos)')

ui.label('Each member')
for tab, (member, v) in zip(st.tabs(list(R.A2)), R.A2.items()):
    with tab:
        net, stages, improve, cv = v['cls']
        det, seg = v['det'], v['seg']
        a, b, c = st.columns(3, gap='medium')
        with a, st.container(border=True, height=330):
            ui.label('Variety classification')
            st.markdown(f'**{net}**')
            st.dataframe(pd.DataFrame(stages, columns=['Stage', 'Accuracy', 'F1']), hide_index=True,
                         width='stretch', column_config={'Accuracy': st.column_config.NumberColumn(format='%.3f'),
                                                         'F1': st.column_config.NumberColumn(format='%.3f')})
            st.caption(f'Improved: {improve} · 5-fold CV accuracy {cv}')
        with b, st.container(border=True, height=330):
            ui.label('Bunch detection')
            st.markdown(f'**{det[0]}**')
            x, y = st.columns(2)
            x.metric('mAP@0.5', f'{det[1]:.3f}')
            y.metric('mAP@0.5:0.95', f'{det[2]:.3f}')
            st.caption(det[3])
        with c, st.container(border=True, height=330):
            ui.label('Bunch segmentation')
            st.markdown(f'**{seg[0]}**')
            x, y = st.columns(2)
            x.metric('mIoU', f'{seg[1]:.3f}')
            y.metric('mDice', f'{seg[2]:.3f}')
            st.caption(seg[3])

st.caption('Classification and segmentation numbers were re-measured by the unified program; detection mAP is from '
           'each member\'s notebook (the program\'s own matcher gives the same order within one point).')

deck.footer('views/assignment2.py')
