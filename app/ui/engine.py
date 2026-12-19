"""
The link between the pages and the unified program.

Everything the pages need from smartpalm goes through here, so the pages never deal with paths,
model ids or caching.
"""
import hashlib
import os
import sys
from pathlib import Path

import streamlit as st

# smartpalm lives one folder above the app (Shared_Group_Files/program/smartpalm)
PROGRAM = Path(os.environ.get('SMARTPALM_PROGRAM', Path(__file__).resolve().parents[2]))
if str(PROGRAM) not in sys.path:
    sys.path.insert(0, str(PROGRAM))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')


# ---- weights from the GitHub release when Google Drive is not mounted (Streamlit Cloud) ----
_RELEASE = 'https://github.com/maimoslmani4-alt/smart-date-palm/releases/download/weights-v1/'
_FILES = {
    "resnet50_improved.keras": "Shared_Group_Files/weights/alhanouf/a2/resnet50_improved.keras",
    "yolov8s_deglet_best.pt": "Mai_2314773/Assignment 2/Models/yolov8s_deglet_best.pt",
    "resnet50_hsv.keras": "Shared_Group_Files/CropRipe/experiments_modified/models/resnet50_hsv.keras",
    "resnet50_hsv_crop.keras": "Shared_Group_Files/CropRipe/experiments_modified/models/resnet50_hsv_crop.keras",
    "deeplabv3plus_best.pt": "Rahaf_2307107/Assignment2/models/deeplabv3plus_best.pt"
}
if not os.path.isdir('/content/drive') and 'SMARTPALM_ROOT' not in os.environ:
    import shutil as _sh, urllib.request as _ur
    _root = Path(__file__).resolve().parents[2] / '_weights'
    os.environ['SMARTPALM_ROOT'] = str(_root)
    _todo = [(n, _root / r) for n, r in _FILES.items() if not (_root / r).exists()]
    for _n, _dst in _todo:
        print('downloading', _n, flush=True)
        _dst.parent.mkdir(parents=True, exist_ok=True)
        _tmp = _dst.with_name(_dst.name + '.part')
        with _ur.urlopen(_RELEASE + _n) as _r, open(_tmp, 'wb') as _f:
            _sh.copyfileobj(_r, _f, 1 << 20)
        _tmp.replace(_dst)

import smartpalm                           # noqa: E402
from smartpalm import config, viz          # noqa: E402

TASKS = smartpalm.TASKS

# The model shown in "Full analysis" for each task: the best test result of the project.
BEST = {
    'variety': 'variety/a2/alhanouf/resnet50_improved',
    'maturity': 'maturity/cropripe/resnet50_hsv_hsvcrop',
    'detection': 'detection/a2/mai/yolov8s',
    'segmentation': 'segmentation/a2/rahaf/deeplabv3plus',
}

# What each task expects as input, shown under the uploader so a wrong photo is not a surprise.
HINTS = {
    'variety': 'Trained on SODA: one date fruit on a plain background.',
    'maturity': 'Trained on KSU: a date bunch on the palm tree.',
    'detection': 'Trained on Deglet Nour: palm photos with one or more bunches.',
    'segmentation': 'Trained on Medjool: a close photo of one bunch (spikelets and rachis).',
}

SOURCE_ORDER = {'CropRipe': 0, 'Modified ResNet50': 1, 'A2': 2, 'A1': 3}


SAMPLES = Path(__file__).resolve().parents[1] / 'samples'     # filled by Make_Test_Samples.ipynb


def samples():
    """Test photos saved next to the app: samples/<task>/<true label>_<n>.jpg."""
    out = []
    for task in TASKS:
        folder = SAMPLES / task
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    out.append({'task': task, 'path': str(f), 'name': f.name,
                                'truth': f.stem.rsplit('_', 1)[0].replace('-', ' ')})
    return out


def root():
    return config.ROOT


def status():
    """How many models have their weights, for the sidebar."""
    rows = smartpalm.list_models()
    return {'root': config.ROOT, 'found': os.path.isdir(config.ROOT),
            'available': sum(r['available'] for r in rows), 'total': len(rows)}


@st.cache_data(show_spinner=False)
def models(task):
    """Available models of a task, best first (contribution, then A2, then A1)."""
    rows = [r for r in smartpalm.list_models(task) if r['available']]
    rows.sort(key=lambda r: (r['id'] != BEST[task], SOURCE_ORDER.get(r['source'], 9), r['member'], r['method']))
    return rows


def label(model_id):
    return smartpalm.registry.BY_ID[model_id]['name']


def digest(data):
    return hashlib.md5(data).hexdigest()


@st.cache_data(show_spinner=False, max_entries=32)
def run(_data, key, task, model_ids):
    """Run the chosen models of one task on the photo. `key` (a hash of the bytes) is what the
    cache looks at, so the same photo and models are not run twice."""
    return smartpalm.analyze(smartpalm.Photo(_data), task, models=list(model_ids))


def boxes_image(row, crop_box=None):
    return viz.draw_boxes(row['image'], row['boxes'], row['scores'], crop_box=crop_box)


def mask_image(row):
    return viz.overlay_mask(row['image'], row['mask'])


def photo_rgb(data):
    return smartpalm.Photo(data).cv_rgb()


def hsv_values(data):
    """The 48 numbers the colour branch of the modified ResNet50 receives for this photo."""
    from smartpalm.models import hsv_hist, crop_input
    return hsv_hist(crop_input(photo_rgb(data), None, 224))
