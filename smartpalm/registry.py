"""
Every model of the group, A1 and A2, plus the CropRipe contribution.

One entry = one model the user can tick in the app. `name` is what the app shows:
    method — source (member)
`files` are relative to the group folder (config.ROOT).
"""
from .config import W, CROPRIPE

TASKS = {
    'variety':      'Date variety (SODA)',
    'maturity':     'Maturity stage (KSU)',
    'detection':    'Bunch detection (Deglet Nour)',
    'segmentation': 'Bunch segmentation (Medjool)',
}

MODELS = []


def _add(**m):
    m['name'] = f"{m['method']} — {m['source']} ({m['member']})"
    MODELS.append(m)


def _classical(task, member, feat, clfs, ann_kind, dataset):
    """The three classifiers (ANN / SVM / KNN) that share one feature pipeline."""
    d = f'{W}/{member.lower()}/a1'
    assets = {'scaler': f'{d}/{feat}_scaler.joblib'}
    if feat in ('sift', 'orb'):
        assets['kmeans'] = f'{d}/{feat}_kmeans.joblib'
    for clf in clfs:
        ext = 'keras' if (clf == 'ann' and ann_kind == 'keras') else 'joblib'
        _add(id=f'{task}/a1/{member.lower()}/{feat}_{clf}', task=task, member=member, source='A1',
             method=f'{clf.upper()} + {feat.upper()}', kind='classical', dataset=dataset,
             feature=f'{member.lower()}_{feat}', assets=assets,
             files={'clf': f'{d}/{feat}_{clf}.{ext}'})


def _cnn(task, member, prep, dataset):
    d = f'{W}/{member.lower()}/a1'
    for key, label in [('cnn_no_dropout', 'CNN without dropout'), ('cnn_dropout', 'CNN with dropout')]:
        _add(id=f'{task}/a1/{member.lower()}/{key}', task=task, member=member, source='A1',
             method=label, kind='keras', dataset=dataset, prep=prep,
             files={'model': f'{d}/{key}.keras'})


def _a2(member, net, stem, prep, lambda_layer=False):
    d = f'{W}/{member.lower()}/a2'
    for key, label in [('tl', 'transfer learning'), ('ft', 'fine-tuned'), ('improved', 'improved')]:
        _add(id=f'variety/a2/{member.lower()}/{stem}_{key}', task='variety', member=member, source='A2',
             method=f'{net} {label}', kind='keras', dataset='soda', prep=prep,
             lambda_layer=lambda_layer, files={'model': f'{d}/{stem}_{key}.keras'})


# ---------------- variety: A1 (SODA, 128 x 128) ----------------
_classical('variety', 'Alhanouf', 'hog', ['ann', 'svm', 'knn'], 'sklearn', 'soda')
_classical('variety', 'Alhanouf', 'sift', ['ann', 'svm', 'knn'], 'sklearn', 'soda')
_cnn('variety', 'Alhanouf', 'soda_128', 'soda')
_classical('variety', 'Mai', 'lbp', ['ann', 'svm', 'knn'], 'keras', 'soda')
_classical('variety', 'Mai', 'orb', ['ann', 'svm', 'knn'], 'keras', 'soda')
_cnn('variety', 'Mai', 'soda_128', 'soda')

# ---------------- variety: A2 (SODA, 224 x 224) ----------------
_a2('Alhanouf', 'ResNet50', 'resnet50', 'soda_224', lambda_layer=True)
_a2('Mai', 'EfficientNetB0', 'effnetb0', 'soda_224')
_a2('Rahaf', 'MobileNetV2', 'mobilenetv2', 'soda_224_mobilenet')
_a2('Jana', 'DenseNet121', 'densenet121', 'soda_224_densenet')

# Until Rahaf's retrain notebook copies them, two of her A2 models are read from her A2 folder.
# A list of paths means "the first one that exists".
_r = 'Rahaf_2307107/Assignment2/models'
for _key, _old in [('tl', 'mobilenetv2_T2-1_transfer_learning.keras'), ('improved', 'mobilenetv2_final.keras')]:
    _m = MODELS[[m['id'] for m in MODELS].index(f'variety/a2/rahaf/mobilenetv2_{_key}')]
    _m['files']['model'] = [_m['files']['model'], f'{_r}/{_old}']

# ---------------- maturity: A1 (KSU, 128 x 128) ----------------
_classical('maturity', 'Rahaf', 'hog', ['ann', 'svm', 'knn'], 'keras', 'ksu')
_classical('maturity', 'Rahaf', 'sift', ['ann', 'svm', 'knn'], 'keras', 'ksu')
_cnn('maturity', 'Rahaf', 'ksu_cv_128', 'ksu')
_classical('maturity', 'Jana', 'lbp', ['ann', 'svm', 'knn'], 'sklearn', 'ksu')
_classical('maturity', 'Jana', 'orb', ['ann', 'svm', 'knn'], 'sklearn', 'ksu')
_cnn('maturity', 'Jana', 'ksu_tf_128', 'ksu')

# ---------------- maturity: CropRipe (our contribution) ----------------
# YOLOv8s finds the bunch, the classifier sees the full photo and the crop, and the two
# probability vectors are averaged (w = 0.5, chosen on the cross-validation folds).
_YOLO = 'Mai_2314773/Assignment 2/Models/yolov8s_deglet_best.pt'
_add(id='maturity/cropripe/resnet50', task='maturity', member='Group', source='CropRipe',
     method='YOLOv8s + ResNet50, full + union crop', kind='cropripe', dataset='ksu',
     size=224, crop='union', scale=1.0, lambda_layer=True, w_full=0.5,
     files={'yolo': _YOLO,
            'full': f'{CROPRIPE}/experiments/models/resnet50_full.keras',
            'crop': f'{CROPRIPE}/experiments/models/resnet50_union.keras'})
_add(id='maturity/cropripe/cnn', task='maturity', member='Group', source='CropRipe',
     method='YOLOv8s + CNN, full + largest crop', kind='cropripe', dataset='ksu',
     size=128, crop='largest', scale=1 / 255.0, lambda_layer=False, w_full=0.5,
     files={'yolo': _YOLO,
            'full': f'{CROPRIPE}/experiments_cnn/models/cnn_full.keras',
            'crop': f'{CROPRIPE}/experiments_cnn/models/cnn_largest.keras'})

# Option 1 (modified well-known model): ResNet50 with a second input, a 48-value HSV colour histogram
# (16 hue + 16 saturation + 16 value bins). Chosen by 5-fold CV over CBAM / HSV / CBAM + HSV.
_MOD = f'{CROPRIPE}/experiments_modified/models/resnet50_hsv.keras'
_add(id='maturity/modified/resnet50_hsv', task='maturity', member='Group', source='Modified ResNet50',
     method='ResNet50 + HSV colour branch', kind='keras_hsv', dataset='ksu', lambda_layer=True,
     files={'model': _MOD})
_add(id='maturity/cropripe/resnet50_hsv', task='maturity', member='Group', source='CropRipe',
     method='YOLOv8s + modified ResNet50 (HSV) full + plain union crop', kind='cropripe', dataset='ksu',
     size=224, crop='union', scale=1.0, lambda_layer=True, w_full=0.5, full_hsv=True,
     files={'yolo': _YOLO, 'full': _MOD,
            'crop': f'{CROPRIPE}/experiments/models/resnet50_union.keras'})
# Final system (Step 6): the HSV branch is also added to the crop model (histogram of the crop);
# w = 0.55 chosen on the out-of-fold predictions of the 5 folds (OOF F1 0.919 vs 0.914).
_add(id='maturity/cropripe/resnet50_hsv_hsvcrop', task='maturity', member='Group', source='CropRipe',
     method='YOLOv8s + modified ResNet50 (HSV), full + HSV union crop (final)', kind='cropripe', dataset='ksu',
     size=224, crop='union', scale=1.0, lambda_layer=True, w_full=0.55, full_hsv=True, crop_hsv=True,
     files={'yolo': _YOLO, 'full': _MOD,
            'crop': f'{CROPRIPE}/experiments_modified/models/resnet50_hsv_crop.keras'})

# ---------------- detection (A2) ----------------
_add(id='detection/a2/alhanouf/fasterrcnn', task='detection', member='Alhanouf', source='A2',
     method='Faster R-CNN', kind='det', arch='fasterrcnn',
     files={'model': 'Alhanouf_2331331/Assignment2/Models/fasterrcnn_best.pt'})
_add(id='detection/a2/mai/yolov8s', task='detection', member='Mai', source='A2',
     method='YOLOv8s', kind='det', arch='yolo', files={'model': _YOLO})
_add(id='detection/a2/rahaf/retinanet', task='detection', member='Rahaf', source='A2',
     method='RetinaNet', kind='det', arch='retinanet',
     files={'model': 'Rahaf_2307107/Assignment2/models/retinanet_best.pt'})
_add(id='detection/a2/jana/ssd', task='detection', member='Jana', source='A2',
     method='SSD300', kind='det', arch='ssd',
     files={'model': 'Jana_2308200/Assignment2/Models/ssd_best.pt'})

# ---------------- segmentation (A2) ----------------
_add(id='segmentation/a2/alhanouf/unet', task='segmentation', member='Alhanouf', source='A2',
     method='U-Net (ResNet34)', kind='seg', arch='unet',
     files={'model': 'Alhanouf_2331331/Assignment2/Models/unet_best.pt'})
_add(id='segmentation/a2/mai/maskrcnn', task='segmentation', member='Mai', source='A2',
     method='Mask R-CNN', kind='seg', arch='maskrcnn',
     files={'model': 'Mai_2314773/Assignment 2/Models/maskrcnn_best.pt'})
_add(id='segmentation/a2/rahaf/deeplabv3plus', task='segmentation', member='Rahaf', source='A2',
     method='DeepLabV3+ (ResNet50)', kind='seg', arch='deeplab',
     files={'model': 'Rahaf_2307107/Assignment2/models/deeplabv3plus_best.pt'})
_add(id='segmentation/a2/jana/fcn', task='segmentation', member='Jana', source='A2',
     method='FCN (ResNet50)', kind='seg', arch='fcn',
     files={'model': 'Jana_2308200/Assignment2/Models/fcn_best.pt'})

BY_ID = {m['id']: m for m in MODELS}
assert len(BY_ID) == len(MODELS), 'duplicate model id'
