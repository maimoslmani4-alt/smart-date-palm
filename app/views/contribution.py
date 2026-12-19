"""Page 4: CropRipe and the modified ResNet50, with the comparison and ablation."""
from pathlib import Path

import altair as alt
import streamlit as st

from ui import components as ui
from ui import deck
from ui import results_data as R
from ui.style import GREEN

ASSETS = Path(__file__).resolve().parents[1] / 'assets'

ui.hero('Our contribution', 'CropRipe: find the bunch, then judge its maturity',
        'A maturity classifier sees the whole photo: sky, leaves and trunk around a bunch that may be small. '
        'CropRipe lets a detector find the bunch first and combines what the classifier sees in the photo '
        'and in the crop.')

a, b, c, d = st.columns(4)
a.metric('Final · test accuracy', '91.1%', '+1.4 vs ResNet50')
b.metric('Final · macro-F1', '0.908', '+0.015')
c.metric('CropRipe on the A1 CNN', '+4.8 F1', 'p < 0.0001')
d.metric('Far errors (≥ 2 stages off)', '0.53%', '-0.41 pts', delta_color='inverse')

ui.label('Pipeline')
st.image(str(ASSETS / 'fig_cropripe_pipeline.png'), width='stretch')

ui.label('How we got there')
steps = [
    ('1 · Detector', 'YOLOv8s (Mai’s A2) chosen over Faster R-CNN: 23 ms vs 143 ms per photo, fewer duplicate boxes.'),
    ('2 · Crop alone', 'Helps the weak CNN, but hurts ResNet50 (F1 0.893 → 0.877). On small bunches the 224-px '
                       'photos give blurry crops: 0.801 vs 0.894.'),
    ('3 · Crop only when small', 'Threshold chosen on CV still lost on test (0.875). Choosing one view is the wrong idea.'),
    ('4 · Fuse both views', 'Average the two probability vectors (w = 0.5, chosen on out-of-fold predictions). '
                            'Each view covers the other’s mistakes.'),
    ('5 · Colour on the crop too', 'The crop model was the weakest member, so it also gets the HSV branch '
                                   '(histogram of the bunch). w = 0.55 on OOF: F1 0.903 → 0.908.'),
]
for col, (title, text) in zip(st.columns(5, gap='medium'), steps):
    with col, st.container(border=True, height=240):
        st.markdown(f'**{title}**')
        st.caption(text)

ui.label('Modified ResNet50 (Option 1)')
left, right = st.columns([1, 1.5], gap='large')
with left:
    st.image(str(ASSETS / 'fig_modified_resnet50.png'), width='stretch')
with right:
    st.markdown('Maturity is mostly colour: green → yellow / red → brown. We give ResNet50 a second input, a '
                '**48-value HSV histogram** (16 hue, 16 saturation, 16 value bins), through a 32-unit layer, '
                'joined with the 2048 image features. It adds **5,664 parameters**. In the final system the crop model '
                'gets the same branch, fed with the histogram of the bunch crop.')
    st.markdown('Three variants were trained on the same 5 folds and chosen **by cross-validation**, before the test:')
    st.dataframe(R.COMPARISON[R.COMPARISON['Classifier'] == 'Modified ResNet50'].iloc[:3]
                 .drop(columns='Classifier').rename(columns={'Pipeline': 'Variant'}),
                 hide_index=True, width='stretch',
                 column_config={k: st.column_config.NumberColumn(format='%.3f')
                                for k in ['CV F1', 'CV std', 'Test accuracy', 'Test F1']})
    st.caption('CBAM (channel + spatial attention) added 0.5 M untrained parameters and lost; colour alone won.')

ui.label('Results')
t1, t2, t3, t4, t5 = st.tabs(['Comparison', 'Ablation', 'Significance', 'Per stage', 'Grad-CAM'])
with t1:
    df = R.COMPARISON.assign(Name=lambda x: x['Classifier'] + ' · ' + x['Pipeline'],
                             Final=lambda x: x['Pipeline'].str.contains('final'))
    st.altair_chart(alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=18).encode(
        x=alt.X('Test F1:Q', scale=alt.Scale(domain=[0.6, 0.92], clamp=True), title='Test macro-F1'),
        y=alt.Y('Name:N', sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.condition('datum.Final', alt.value(GREEN), alt.value('#B9C9BE')),
        tooltip=['Classifier', 'Pipeline', 'Test accuracy', 'Test F1', 'CV F1', 'Far errors (%)'],
    ).properties(height=330), width='stretch')
    st.dataframe(R.COMPARISON, hide_index=True, width='stretch', height=38 + 35 * len(R.COMPARISON),
                 column_config={k: st.column_config.NumberColumn(format='%.3f')
                                for k in ['CV F1', 'CV std', 'Test accuracy', 'Test F1']})
    st.caption('CV = 5-fold on 2,305 train + validation photos; test = 3,604 photos. '
               'ResNet50 fusion CV uses folds 2–4 (full-image probabilities of folds 0–1 were not saved). '
               'Final fusion: pooled out-of-fold F1 (no per-fold std).')
with t2:
    st.dataframe(R.ABLATION, hide_index=True, width='stretch')
    st.markdown('The crop alone costs 1.6 points; the colour branch in both views and the fusion together add '
                '1.5 points, at twice the classifier parameters plus the detector.')
with t3:
    st.dataframe(R.MCNEMAR, hide_index=True, width='stretch')
    st.caption('McNemar exact test. Fixed = photos the second model gets right and the first gets wrong.')
with t4:
    st.dataframe(R.STAGE_RECALL, hide_index=True, width='stretch', column_config={
        k: st.column_config.NumberColumn(format='%.3f') for k in R.STAGE_RECALL.columns[1:]})
    st.caption('Khalal with Rutab, a transition stage that mixes the colours of its neighbours, is the hardest for every model.')
with t5:
    st.image(str(ASSETS / 'fig_gradcam.png'), width='stretch')
    st.caption('Grad-CAM of the full-photo modified ResNet50 on KSU test photos. Top: correct predictions look at the bunch. '
               'Bottom: several errors look at fronds or the photo edge, and all are made with a confidence close to 1.')

deck.footer('views/contribution.py')
