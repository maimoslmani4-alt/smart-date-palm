"""
Loading the saved models and running them on a list of photos.

Models are loaded the first time they are needed and then kept in memory, so the app pays the
loading cost once. unload() frees them (useful on Colab when switching tasks).
"""
import os
import time
import numpy as np
import cv2

from . import config
from .registry import BY_ID
from .features import FEATURES
from .prep import PREP

_cache = {}
CHUNK = 256          # photos prepared at once for the Keras models


# ------------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------------
def resolve(rel):
    """Absolute path of a weight file; a list means: the first candidate that exists."""
    for r in (rel if isinstance(rel, list) else [rel]):
        p = config.path(r)
        if os.path.exists(p):
            return p
    return None


def missing_files(m):
    files = dict(m['files'])
    files.update(m.get('assets', {}))
    return [k for k, rel in files.items() if resolve(rel) is None]


def is_available(m):
    return not missing_files(m)


def unload():
    _cache.clear()
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _cached(key, loader):
    if key not in _cache:
        _cache[key] = loader()
    return _cache[key]


def _device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------------------------------------
# loaders
# ------------------------------------------------------------------------------------------------
def _load_keras(path, lambda_layer=False):
    import tensorflow as tf
    from tensorflow import keras
    tf.get_logger().setLevel('ERROR')             # hides the retracing warnings of model.predict
    if lambda_layer:
        # ResNet50 models wrap preprocess_input in a Lambda layer, which Keras 3 only reloads
        # when the function is given back by name and safe_mode is off
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return keras.models.load_model(path, custom_objects={'preprocess_input': preprocess_input},
                                       safe_mode=False, compile=False)
    return keras.models.load_model(path, compile=False)


def _load_joblib(path):
    import joblib
    return joblib.load(path)


def _load_any(rel, lambda_layer=False):
    p = resolve(rel)
    if p is None:
        raise FileNotFoundError(f'weights not found: {rel}')
    if p.endswith('.keras'):
        return _cached(p, lambda: _load_keras(p, lambda_layer))
    if p.endswith('.joblib'):
        return _cached(p, lambda: _load_joblib(p))
    raise ValueError(p)


def _load_yolo(rel):
    p = resolve(rel)
    def load():
        from ultralytics import YOLO
        return YOLO(p)
    return _cached(p, load)


def _build_torch(arch):
    """Same architecture as in the A2 notebooks, without downloading any pre-trained weights
    (the saved state_dict replaces all of them)."""
    import torch
    from torch import nn
    if arch == 'fasterrcnn':
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=640, max_size=640)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
        return m
    if arch == 'retinanet':
        from torchvision.models.detection import retinanet_resnet50_fpn
        m = retinanet_resnet50_fpn(weights=None, weights_backbone=None, min_size=640, max_size=640)
        head = m.head.classification_head
        head.cls_logits = nn.Conv2d(head.cls_logits.in_channels, head.num_anchors * 2, 3, 1, 1)
        head.num_classes = 2
        return m
    if arch == 'ssd':
        from torchvision.models.detection import ssd300_vgg16
        from torchvision.models.detection.ssd import SSDClassificationHead
        from torchvision.models.detection import _utils as det_utils
        m = ssd300_vgg16(weights=None, weights_backbone=None)
        in_ch = det_utils.retrieve_out_channels(m.backbone, (300, 300))
        m.head.classification_head = SSDClassificationHead(in_ch, m.anchor_generator.num_anchors_per_location(), 2)
        return m
    if arch == 'unet':
        import segmentation_models_pytorch as smp
        return smp.Unet(encoder_name='resnet34', encoder_weights=None, in_channels=3, classes=3)
    if arch == 'deeplab':
        import segmentation_models_pytorch as smp
        return smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, classes=3,
                                 decoder_atrous_rates=(6, 12, 18))
    if arch == 'fcn':
        from torchvision.models.segmentation import fcn_resnet50
        m = fcn_resnet50(weights=None, weights_backbone=None, aux_loss=True)
        m.classifier[4] = nn.Conv2d(512, 3, 1)
        m.aux_classifier[4] = nn.Conv2d(256, 3, 1)
        return m
    if arch == 'maskrcnn':
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=512, max_size=768)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 3)
        return m
    raise ValueError(arch)


def _load_torch(arch, rel):
    p = resolve(rel)
    def load():
        import torch
        m = _build_torch(arch)
        m.load_state_dict(torch.load(p, map_location='cpu'))
        return m.to(_device()).eval()
    return _cached(p, load)


# ------------------------------------------------------------------------------------------------
# classification
# ------------------------------------------------------------------------------------------------
def _cls_result(m, probs=None, label=None):
    classes = config.SODA_CLASSES if m['dataset'] == 'soda' else config.KSU_CLASSES
    if probs is not None:
        label = int(np.argmax(probs))
    out = {'label_idx': int(label), 'label': classes[int(label)], 'confidence': None, 'probs': None}
    if probs is not None:
        out['confidence'] = float(probs[label])
        out['probs'] = {c: float(p) for c, p in zip(classes, probs)}
    return out


def _features(m, photos, feat_cache):
    """Raw features of all photos; ANN, SVM and KNN of one member share them, so they are
    computed once. The extraction time is remembered and added to each of the three models."""
    key = m['feature']
    if key not in feat_cache:
        assets = {k: _load_any(v) for k, v in m['assets'].items()}
        t0 = time.time()
        feats = []
        for p in photos:
            feats.append(FEATURES[key](p, assets))
            p._cache.clear()
        X = np.stack(feats)
        feat_cache[key] = (X, (time.time() - t0) / len(photos) * 1000)
    return feat_cache[key]


def _run_classical(m, photos, X):
    X = _load_any(m['assets']['scaler']).transform(X)
    clf = _load_any(m['files']['clf'])
    if hasattr(clf, 'layers'):                      # Keras ANN
        probs = clf.predict(X, verbose=0, batch_size=256)
        return [_cls_result(m, probs=p) for p in probs]
    labels = clf.predict(X)
    res = [_cls_result(m, label=lab) for lab in labels]
    # MLP and KNN give probabilities; the SVMs were trained without probability=True, so label only
    if hasattr(clf, 'predict_proba') and getattr(clf, 'probability', True):
        classes = config.SODA_CLASSES if m['dataset'] == 'soda' else config.KSU_CLASSES
        for r, p in zip(res, clf.predict_proba(X)):
            r['confidence'] = float(p[r['label_idx']])
            r['probs'] = {c: float(v) for c, v in zip(classes, p)}
    return res


def hsv_hist(rgb, bins=16):
    # colour input of the modified ResNet50: hue, saturation and value histograms of the
    # 224 x 224 photo, each normalised to sum to 1 (Step 3 notebook)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [bins], [0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [bins], [0, 256]).ravel()
    return np.concatenate([h / h.sum(), s / s.sum(), v / v.sum()]).astype('float32')


def _hsv_inputs(rgb224_list):
    X = np.stack(rgb224_list)
    return [X.astype(np.float32), np.stack([hsv_hist(x) for x in rgb224_list])]


def _run_keras_hsv(m, photos):
    model = _load_any(m['files']['model'], True)
    imgs = [crop_input(p.cv_rgb(), None, 224) for p in photos]
    probs = model.predict(_hsv_inputs(imgs), verbose=0, batch_size=32)
    return [_cls_result(m, probs=p) for p in probs]


def _run_keras(m, photos):
    model = _load_any(m['files']['model'], m.get('lambda_layer', False))
    X = np.stack([PREP[m['prep']](p) for p in photos])
    probs = model.predict(X, verbose=0, batch_size=32)
    return [_cls_result(m, probs=p) for p in probs]


# ------------------------------------------------------------------------------------------------
# CropRipe
# ------------------------------------------------------------------------------------------------
def pick_box(boxes, scores, strategy):
    if strategy == 'full' or len(boxes) == 0:
        return None
    b = np.asarray(boxes)
    if strategy == 'top1':
        return b[int(np.argmax(scores))]
    if strategy == 'largest':
        return b[int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))]
    if strategy == 'union':
        return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])
    raise ValueError(strategy)


def crop_input(rgb, box, size, margin=0.10):
    # 10% margin around the box, then resized to the classifier input (same as Step 2)
    if box is not None:
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
        rgb = rgb[y1:y2, x1:x2]
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)


def yolo_boxes(photos, rel):
    """Bunch boxes on each photo (YOLO reads numpy images as BGR, like cv2.imread in Step 1)."""
    yolo = _load_yolo(rel)
    out = []
    for i in range(0, len(photos), 16):
        chunk = photos[i:i + 16]
        for r in yolo.predict([p.cv_bgr() for p in chunk], imgsz=640, conf=config.DET_CONF, verbose=False):
            out.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        for p in chunk:                             # a decoded phone photo is ~36 MB; do not keep it
            p._cache.clear()
    return out


def _run_cropripe(m, photos):
    dets = yolo_boxes(photos, m['files']['yolo'])
    full_m = _load_any(m['files']['full'], m['lambda_layer'])
    crop_m = _load_any(m['files']['crop'], m['lambda_layer'])
    boxes = [pick_box(b, s, m['crop']) for b, s in dets]
    full_imgs = [crop_input(p.cv_rgb(), None, m['size']) for p in photos]
    if m.get('full_hsv'):                            # modified ResNet50 also takes the colour histogram
        Xf = _hsv_inputs(full_imgs)
    else:
        Xf = np.stack(full_imgs).astype(np.float32) * m['scale']
    crop_imgs = [crop_input(p.cv_rgb(), b, m['size']) for p, b in zip(photos, boxes)]
    if m.get('crop_hsv'):                            # crop model with the HSV branch: histogram of the crop
        Xc = _hsv_inputs(crop_imgs)
    else:
        Xc = np.stack(crop_imgs).astype(np.float32) * m['scale']
    pf = full_m.predict(Xf, verbose=0, batch_size=32)
    pc = crop_m.predict(Xc, verbose=0, batch_size=32)
    fused = m['w_full'] * pf + (1 - m['w_full']) * pc
    res = []
    for k in range(len(photos)):
        r = _cls_result(m, probs=fused[k])
        r['parts'] = {'full image': _cls_result(m, probs=pf[k]), 'crop': _cls_result(m, probs=pc[k])}
        r['detected'] = boxes[k] is not None
        r['crop_box'] = None if boxes[k] is None else [float(v) for v in boxes[k]]
        r['all_boxes'] = dets[k][0].tolist()
        res.append(r)
    return res


# ------------------------------------------------------------------------------------------------
# detection
# ------------------------------------------------------------------------------------------------
def _run_det(m, photos, keep_images=True):
    conf = config.DET_CONF
    if m['arch'] == 'yolo':
        res = []
        for (b, s), p in zip(yolo_boxes(photos, m['files']['model']), photos):
            res.append({'boxes': b.tolist(), 'scores': s.tolist(), 'count': len(b), 'image': np.array(p.pil()) if keep_images else None})
        return res

    import torch
    import torchvision.transforms.functional as TF
    model = _load_torch(m['arch'], m['files']['model'])
    dev = _device()
    res = []
    with torch.no_grad():
        for p in photos:
            img = p.pil()
            scale = 1.0
            if m['arch'] == 'ssd':                   # Jana shrank images to at most 640 px before SSD
                scale = min(1.0, 640 / max(img.size))
                if scale < 1:
                    img = img.resize((round(img.width * scale), round(img.height * scale)))
            out = model([TF.to_tensor(img).to(dev)])[0]
            keep = out['scores'] >= conf
            boxes = (out['boxes'][keep] / scale).cpu().numpy()
            scores = out['scores'][keep].cpu().numpy()
            order = np.argsort(-scores)
            res.append({'boxes': boxes[order].tolist(), 'scores': scores[order].tolist(),
                        'count': int(keep.sum()), 'image': np.array(p.pil()) if keep_images else None})
            p._cache.clear()
    return res


# ------------------------------------------------------------------------------------------------
# segmentation
# ------------------------------------------------------------------------------------------------
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seg_input(photo):
    """The models were trained on 768 x 512 Medjool images; other photos are resized to that
    (portrait photos to 512 x 768), which also keeps the sides divisible by 32."""
    from PIL import Image
    img = photo.pil()
    size = (768, 512) if img.width >= img.height else (512, 768)
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.array(img)


def _run_seg(m, photos, keep_images=True):
    import torch
    import torchvision.transforms.functional as TF
    model = _load_torch(m['arch'], m['files']['model'])
    dev = _device()
    res = []
    with torch.no_grad():
        for p in photos:
            rgb = seg_input(p)
            if m['arch'] == 'maskrcnn':
                # instances -> one label map: spikelets first, rachis drawn on top (Mai's A2)
                out = model([TF.to_tensor(rgb).to(dev)])[0]
                keep = out['scores'] >= 0.5
                masks = (out['masks'][keep, 0] > 0.5).cpu().numpy()
                labels = out['labels'][keep].cpu().numpy()
                mask = np.zeros(rgb.shape[:2], np.uint8)
                for cls in (1, 2):
                    for mk in masks[labels == cls]:
                        mask[mk] = cls
            else:
                x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
                x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(dev)
                y = model(x)
                y = y['out'] if isinstance(y, dict) else y
                mask = y.float().argmax(1)[0].cpu().numpy().astype(np.uint8)
            n = mask.size
            p._cache.clear()
            res.append({'mask': mask, 'image': rgb if keep_images else None,
                        'percent': {c: float((mask == k).sum() / n * 100) for k, c in enumerate(config.SEG_CLASSES)}})
    return res


# ------------------------------------------------------------------------------------------------
def load(model_id):
    """Load every file of a model (done before timing, so the time is inference only)."""
    m = BY_ID[model_id]
    lam = m.get('lambda_layer', False)
    for key, rel in list(m['files'].items()) + list(m.get('assets', {}).items()):
        if m['kind'] in ('det', 'seg') and key == 'model' and m.get('arch') != 'yolo':
            _load_torch(m['arch'], rel)
        elif key == 'yolo' or m.get('arch') == 'yolo':
            _load_yolo(rel)
        else:
            _load_any(rel, lam)


def run_model(model_id, photos, feat_cache=None, keep_images=True):
    """Predictions of one model for a list of Photo objects, plus the time per image (ms).
    keep_images=False drops the copy of each photo from detection / segmentation results; a long
    test run keeps only boxes and masks, because full-size phone photos fill the RAM quickly."""
    m = BY_ID[model_id]
    feat_cache = {} if feat_cache is None else feat_cache
    load(model_id)
    extra_ms = 0.0
    if m['kind'] == 'classical':
        X, extra_ms = _features(m, photos, feat_cache)
    t0 = time.time()
    kind = m['kind']
    if kind == 'classical':
        res = _run_classical(m, photos, X)
    elif kind in ('keras', 'keras_hsv', 'cropripe'):
        # in chunks: 3,604 test photos as float32 224 x 224 inputs would need several GB at once
        fn = {'keras': _run_keras, 'keras_hsv': _run_keras_hsv, 'cropripe': _run_cropripe}[kind]
        res = []
        for i in range(0, len(photos), CHUNK):
            chunk = photos[i:i + CHUNK]
            res += fn(m, chunk)
            for p in chunk:
                p._cache.clear()
    elif kind == 'det':
        res = _run_det(m, photos, keep_images)
    elif kind == 'seg':
        res = _run_seg(m, photos, keep_images)
    else:
        raise ValueError(kind)
    ms = (time.time() - t0) / max(len(photos), 1) * 1000 + extra_ms
    return res, ms
