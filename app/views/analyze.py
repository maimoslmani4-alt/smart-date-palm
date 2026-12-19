"""Upload a photo and see what the models say about it."""
import colorsys
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st

from ui import components as ui
from ui import deck, engine

FULL, COMPARE = 'Full analysis', 'Compare models'
CLASSIFICATION = ('variety', 'maturity')
SHORT = {'variety': 'Variety', 'maturity': 'Maturity', 'detection': 'Detection', 'segmentation': 'Segmentation'}

ui.hero('Live demo', 'What does this date photo show?')


# ------------------------------------------------------------------------------------------------
# result cards
# ------------------------------------------------------------------------------------------------
def colour_branch(data):
    """The HSV histogram the modified ResNet50 reads: hue bars drawn in their own colour."""
    h = engine.hsv_values(data)
    rows = []
    for k, v in enumerate(h):
        channel, b = ['Hue', 'Saturation', 'Value'][k // 16], k % 16
        if channel == 'Hue':                      # OpenCV hue 0..180 -> show the real colour of the bin
            r, g, bl = colorsys.hsv_to_rgb((b + 0.5) / 16 * 180 / 360, 0.8, 0.85)
        else:
            r = g = bl = 0.35 + 0.5 * (b / 15)
        rows.append({'Channel': channel, 'Bin': b, 'Share': float(v),
                     'colour': '#%02x%02x%02x' % (int(r * 255), int(g * 255), int(bl * 255))})
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X('Channel:N', sort=['Hue', 'Saturation', 'Value'], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Bin:O'),
        y=alt.Y('Share:Q', title=None, axis=alt.Axis(format='%')),
        color=alt.Color('colour:N', scale=None),
        tooltip=['Channel', 'Bin', alt.Tooltip('Share:Q', format='.1%')],
    ).properties(height=150)
    st.altair_chart(chart, width='stretch')
    st.caption('16 bins per channel, each channel sums to 100%. These 48 numbers enter the colour branch.')


def classification_card(task, row, data):
    ui.label(engine.TASKS[task])
    conf = f"{row['confidence'] * 100:.1f}% confidence" if row.get('confidence') is not None else 'no probability (hard vote)'
    ui.answer(row['label'], conf)
    if row.get('probs'):
        ui.prob_bars(row['probs'])
    if 'parts' in row:                               # CropRipe: the two views it averaged
        full, crop = row['parts']['full image'], row['parts']['crop']
        ui.pills((f"Full photo: {full['label']} {full['confidence'] * 100:.0f}%", ''),
                 (f"Crop: {crop['label']} {crop['confidence'] * 100:.0f}%", ''),
                 ('Bunch found' if row['detected'] else 'No bunch found, full photo used',
                  'green' if row['detected'] else 'date'))
        if row['detected']:
            with st.expander('What the detector cropped'):
                img = engine.viz.draw_boxes(engine.photo_rgb(data), row['all_boxes'], crop_box=row['crop_box'])
                st.image(img, caption='Red: bunches found by YOLOv8s · Green: region given to the classifier',
                         width='stretch')
    if 'hsv' in row.get('id', ''):
        with st.expander('What the colour branch sees'):
            colour_branch(data)
    ui.model_line(row)


def detection_card(row):
    ui.label(engine.TASKS['detection'])
    n = row['count']
    ui.answer(f"{n} bunch{'es' if n != 1 else ''}", f'boxes with score ≥ {engine.config.DET_CONF}')
    st.image(engine.boxes_image(row), width='stretch')
    ui.model_line(row)


def segmentation_card(row):
    ui.label(engine.TASKS['segmentation'])
    st.image(engine.mask_image(row), width='stretch')
    ui.seg_legend(row['percent'])
    ui.model_line(row)


def card(task, row, data):
    with st.container(border=True):
        if 'error' in row:
            ui.label(engine.TASKS[task])
            st.error(f"{row['name']} could not run: {row['error']}")
        elif task in CLASSIFICATION:
            classification_card(task, row, data)
        elif task == 'detection':
            detection_card(row)
        else:
            segmentation_card(row)


# ------------------------------------------------------------------------------------------------
# the two modes
# ------------------------------------------------------------------------------------------------
def show_full(result, data):
    rows = {t: r[0] for t, r in result.items() if r}
    cls = [t for t in CLASSIFICATION if t in rows]
    seg = [t for t in ('detection', 'segmentation') if t in rows]
    for group in (cls, seg):
        if group:
            cols = st.columns(len(group), gap='medium')
            for col, task in zip(cols, group):
                with col:
                    card(task, rows[task], data)


def show_compare(task, rows, data):
    ok = [r for r in rows if 'error' not in r]
    failed = [r for r in rows if 'error' in r]

    if task in CLASSIFICATION and ok:
        votes = Counter(r['label'] for r in ok)
        top, n = votes.most_common(1)[0]
        with st.container(border=True):
            ui.label(f'{engine.TASKS[task]} · majority of {len(ok)} models')
            ui.answer(top, f'{n} of {len(ok)} models agree · '
                           + ' · '.join(f'{k}: {v}' for k, v in votes.most_common()[1:]) if len(votes) > 1
                      else f'all {len(ok)} models agree')

        table = pd.DataFrame([{
            'Model': r['method'], 'Source': r['source'], 'Member': r['member'],
            'Prediction': r['label'], 'Confidence': r.get('confidence'), 'Time (ms)': r['time_ms'],
        } for r in ok])
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Confidence': st.column_config.ProgressColumn('Confidence', min_value=0.0, max_value=1.0, format='percent'),
            'Time (ms)': st.column_config.NumberColumn(format='%.0f'),
        })

        with_probs = [r for r in ok if r.get('probs')]
        if with_probs:
            ui.label('Probabilities of one model')
            pick = st.selectbox('Model', range(len(with_probs)), format_func=lambda k: with_probs[k]['name'],
                                label_visibility='collapsed')
            with st.container(border=True):
                classification_card(task, with_probs[pick], data)

    elif ok:                                          # detection / segmentation: one picture per model
        for i in range(0, len(ok), 2):
            cols = st.columns(2, gap='medium')
            for col, row in zip(cols, ok[i:i + 2]):
                with col, st.container(border=True):
                    if task == 'detection':
                        detection_card(row)
                    else:
                        segmentation_card(row)

    if failed:
        with st.expander(f'{len(failed)} model(s) could not run'):
            for r in failed:
                st.markdown(f"**{r['name']}** — `{r['error']}`")


# ------------------------------------------------------------------------------------------------
# page
# ------------------------------------------------------------------------------------------------
left, right = st.columns([1, 2.1], gap='large')

with left:
    ui.label('1 · Photo')
    source = st.segmented_control('Source', ['Test photo', 'Upload'], default='Test photo',
                                  label_visibility='collapsed') or 'Test photo'
    data, truth, sample_task = None, None, None
    if source == 'Upload':
        upload = st.file_uploader('Photo', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'], label_visibility='collapsed')
        data = upload.getvalue() if upload else None
    else:
        pool = engine.samples()
        if not pool:
            st.caption('No test photos yet: run Make_Test_Samples.ipynb once, or upload a photo.')
        else:
            pick = st.selectbox('Test photo', range(len(pool)), label_visibility='collapsed',
                                format_func=lambda k: f"{SHORT[pool[k]['task']]} · {pool[k]['name']}")
            sample = pool[pick]
            with open(sample['path'], 'rb') as f:
                data = f.read()
            sample_task = sample['task']
            truth = sample['truth'] if sample_task in CLASSIFICATION else None
    if data:
        st.image(data, width='stretch')
        if truth:
            ui.pills((f'True label: {truth}', 'green'))

    ui.label('2 · What to run')
    mode = st.segmented_control('Mode', [FULL, COMPARE], default=FULL, label_visibility='collapsed') or FULL

    if mode == FULL:
        boxes = st.columns(2)
        tasks = [t for k, t in enumerate(engine.TASKS) if boxes[k % 2].checkbox(SHORT[t], value=True, key=f'task_{t}')]
        st.caption('Runs the best model of each task.')
        plan = {t: [m['id'] for m in engine.models(t)][:1] for t in tasks}
    else:
        task_list = list(engine.TASKS)
        task = st.selectbox('Task', task_list, format_func=engine.TASKS.get,
                            index=task_list.index(sample_task) if sample_task else 0)
        st.caption(engine.HINTS[task])
        options = [m['id'] for m in engine.models(task)]
        chosen = st.multiselect('Models', options, default=options, format_func=engine.label,
                                placeholder='Choose models')
        plan = {task: chosen}

    n_models = sum(len(v) for v in plan.values())
    go = st.button(f'Analyze with {n_models} model{"s" if n_models != 1 else ""}', type='primary',
                   width='stretch', disabled=not data or n_models == 0)

with right:
    if go:
        key = engine.digest(data)
        result = {}
        with st.spinner(f'Running {n_models} models… the first run also loads the weights.'):
            for t, ids in plan.items():
                if ids:
                    result[t] = engine.run(data, key, t, tuple(ids))
        st.session_state['last'] = {'key': key, 'mode': mode, 'result': result}

    last = st.session_state.get('last')
    if not data:
        with st.container(border=True):
            ui.label('Waiting for a photo')
            st.markdown('Pick a test photo or upload your own on the left, choose **Full analysis** for one answer per task or '
                        '**Compare models** to see every model of one task side by side.')
            for t, hint in engine.HINTS.items():
                st.markdown(f'- **{engine.TASKS[t]}** — {hint}')
    elif not last or last['key'] != engine.digest(data):
        st.info('Press **Analyze** to run the models on this photo.')
    elif last['mode'] == FULL:
        show_full(last['result'], data)
    else:
        (task_done, rows), = last['result'].items()
        show_compare(task_done, rows, data)

deck.footer('views/analyze.py')
