"""Page 1: the problem, the data and the team."""
import streamlit as st

from ui import components as ui
from ui import deck, engine

ui.hero('CPCS 432 · Artificial Intelligence II · Group 1', 'Smart Date Palm',
        'Computer vision for Saudi dates: which variety is it, how ripe is the bunch, where are the '
        'bunches on the palm, and which pixels belong to the fruit.')

left, right = st.columns([1.15, 1], gap='large')
with left:
    ui.label('The problem')
    st.markdown('Sorting dates by variety and picking each bunch at the right maturity stage is still done '
                'by eye. It is slow, it depends on the worker, and a bunch picked one stage too early or too '
                'late loses value. A camera and a model can give the same answer every time.')
    ui.label('What we built')
    st.markdown('- **Assignment 1** — classical features (HOG, SIFT, LBP, ORB) with ANN, SVM and KNN, and a small CNN.\n'
                '- **Assignment 2** — transfer learning for variety, plus bunch detection and segmentation.\n'
                '- **Contribution (CropRipe)** — detect the bunch first, then judge its maturity from the photo '
                'and the crop together, with a ResNet50 we modified to read colour directly.\n'
                '- **One program** that loads all 57 models, and this app on top of it.')
with right:
    with st.container(border=True):
        ui.label('Final result · maturity, 3,604 test photos')
        a, b = st.columns(2)
        a.metric('Accuracy', '91.1%')
        b.metric('Macro-F1', '0.908')
        st.caption('CropRipe with the modified ResNet50. The A1 baseline on the same photos: 74.9%.')

ui.label('Datasets')
DATA = [
    ('variety', 'SODA', '5 varieties: Ajwa, Khalas, Medjool, Sagai, Sukkari', '38 test photos'),
    ('maturity', 'KSU date maturity', '5 stages: Immature → Tamar', '5,909 photos, 3,604 for test'),
    ('detection', 'Deglet Nour', 'Boxes around date bunches', '230 test photos'),
    ('segmentation', 'Medjool', 'Masks: spikelets and rachis', '22 test photos'),
]
first = {}
for s in engine.samples():
    first.setdefault(s['task'], s['path'])
for col, (task, name, what, size) in zip(st.columns(4, gap='medium'), DATA):
    with col, st.container(border=True):
        if task in first:
            st.image(first[task], width='stretch')
        st.markdown(f'**{name}**')
        st.caption(f'{what}  \n{size}')

ui.label('Team')
st.markdown('| Member | Assignment 1 | A2 classification | A2 detection | A2 segmentation |\n'
            '| --- | --- | --- | --- | --- |\n'
            '| Alhanouf | HOG, SIFT, CNN · variety | ResNet50 | Faster R-CNN | U-Net |\n'
            '| Mai | LBP, ORB, CNN · variety | EfficientNetB0 | YOLOv8s | Mask R-CNN |\n'
            '| Rahaf | HOG, SIFT, CNN · maturity | MobileNetV2 | RetinaNet | DeepLabV3+ |\n'
            '| Jana | LBP, ORB, CNN · maturity | DenseNet121 | SSD300 | FCN |')

deck.footer('views/overview.py')
