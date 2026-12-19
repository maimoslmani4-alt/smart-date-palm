"""Page 2: Assignment 1 in one view (classical features vs a small CNN)."""
import streamlit as st

from ui import components as ui
from ui import deck, engine
from ui import results_data as R

ui.hero('Assignment 1', 'Hand-crafted features vs a small CNN')

left, right = st.columns([1.4, 1], gap='large')
with left:
    ui.label('Best model of each member · test set')
    st.dataframe(R.A1_BEST, hide_index=True, width='stretch', column_config={
        'Test accuracy': st.column_config.NumberColumn(format='%.3f'),
        'Test F1': st.column_config.NumberColumn(format='%.3f')})
with right:
    with st.container(border=True):
        ui.label('What we learned')
        st.markdown('- **Variety:** shape and texture features work: SVM + HOG reaches 84%.\n'
                    '- **Maturity:** every hand-crafted feature stays under 42%. They are computed on grey '
                    'images, and maturity is mostly a **colour** change.\n'
                    '- The CNN sees colour and reaches 75% on maturity, which led to Assignment 2 and to '
                    'the colour branch of our contribution.')

check = R.load_verification(engine.root())
if check is not None:
    with st.expander('All 32 Assignment 1 models (measured by the unified program)'):
        df = check[check['Source'] == 'A1'][['part', 'Member', 'Model', 'accuracy', 'f1']].rename(
            columns={'part': 'Task', 'accuracy': 'Test accuracy', 'f1': 'Test F1'})
        df['Task'] = df['Task'].map({'A1 variety': 'Variety', 'maturity': 'Maturity'})
        st.dataframe(df, hide_index=True, width='stretch', height=38 + 35 * len(df), column_config={
            'Test accuracy': st.column_config.NumberColumn(format='%.3f'),
            'Test F1': st.column_config.NumberColumn(format='%.3f')})

deck.footer('views/assignment1.py')
