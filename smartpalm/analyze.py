"""
The entry point of the program.

    from smartpalm import analyze
    results = analyze('date.jpg', task='variety')

runs every available model of that task on the image and returns one result per model, in the
order of the registry, so the app can show all answers side by side.
"""
from .photo import Photo, as_photos
from .registry import MODELS, BY_ID, TASKS
from . import models as _m


def list_models(task=None):
    """Models of a task with their availability (False if a weight file is missing)."""
    out = []
    for m in MODELS:
        if task is None or m['task'] == task:
            miss = _m.missing_files(m)
            out.append({'id': m['id'], 'name': m['name'], 'task': m['task'], 'member': m['member'],
                        'source': m['source'], 'method': m['method'], 'available': not miss, 'missing': miss})
    return out


def _header(m):
    return {'id': m['id'], 'name': m['name'], 'task': m['task'], 'member': m['member'],
            'source': m['source'], 'method': m['method']}


def analyze_batch(images, task=None, models=None, keep_images=False, unload_after=False):
    """Run models on many images (no photo copies kept in the results unless keep_images=True;
    unload_after=True frees each model once it has run, for long test runs). Returns {model_id: {'results': [...one per image], 'ms': float}}
    or {'error': ...} for a model that could not run."""
    photos = as_photos(images)
    ids = models or [m['id'] for m in MODELS if m['task'] == task and _m.is_available(m)]
    feat_cache, out = {}, {}
    for mid in ids:
        m = BY_ID[mid]
        miss = _m.missing_files(m)
        if miss:
            out[mid] = {'error': 'weights not found: ' + ', '.join(miss)}
            continue
        try:
            res, ms = _m.run_model(mid, photos, feat_cache, keep_images)
            out[mid] = {'results': res, 'ms': ms}
        except Exception as e:                      # one broken model must not stop the others
            out[mid] = {'error': f'{type(e).__name__}: {e}'}
        if unload_after:
            _m.unload()
        for p in photos:                            # decoded copies are rebuilt per model, so thousands
            p._cache.clear()                        # of test images do not fill the memory
    return out


def analyze(image, task, models=None):
    """One image, one task. Returns a list with one dict per model:
    classification -> label, confidence, probs;  detection -> boxes, scores, count;
    segmentation -> mask, percent;  always -> name, member, source, time_ms (or error)."""
    if task not in TASKS:
        raise ValueError(f'task must be one of {list(TASKS)}')
    batch = analyze_batch([Photo(image)], task, models, keep_images=True)
    rows = []
    for mid, r in batch.items():
        row = _header(BY_ID[mid])
        if 'error' in r:
            row['error'] = r['error']
        else:
            row.update(r['results'][0])
            row['time_ms'] = r['ms']
        rows.append(row)
    return rows
