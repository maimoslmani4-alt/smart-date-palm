"""
Numbers shown on the results page.

The CropRipe tables come from Shared_Group_Files/CropRipe/report_tables (test set of 3,604 KSU
images, CV = 5 folds on train+val). The per-model A1 / A2 numbers are read at run time from
program/verification_results.csv, written by the check notebook.
"""
import pandas as pd

COMPARISON = pd.DataFrame([
    # classifier, pipeline, CV F1, CV std, test acc, test F1, far errors %
    ('CNN (A1, Jana)', 'Full image', 0.728, 0.021, 0.754, 0.721, 4.58),
    ('CNN (A1, Jana)', 'Crop only', 0.751, 0.017, 0.783, 0.753, 3.05),
    ('CNN (A1, Jana)', 'CropRipe fusion', 0.772, 0.025, 0.799, 0.769, 2.83),
    ('ResNet50 (A2, Alhanouf)', 'Full image', 0.894, 0.014, 0.897, 0.893, 0.94),
    ('ResNet50 (A2, Alhanouf)', 'Crop only', 0.892, 0.018, 0.883, 0.877, 1.44),
    ('ResNet50 (A2, Alhanouf)', 'CropRipe fusion', 0.906, 0.014, 0.902, 0.898, 0.83),
    ('Modified ResNet50', '+ CBAM', 0.881, 0.028, 0.878, 0.864, 1.80),
    ('Modified ResNet50', '+ CBAM + HSV', 0.890, 0.021, 0.889, 0.884, 1.11),
    ('Modified ResNet50', '+ HSV branch', 0.897, 0.024, 0.902, 0.900, 0.72),
    ('Modified ResNet50', 'Crop + HSV branch', 0.906, 0.017, 0.892, 0.885, 1.08),
    ('Modified ResNet50', 'CropRipe fusion, HSV full + plain crop', 0.914, 0.020, 0.905, 0.903, 0.80),
    ('Modified ResNet50', 'CropRipe fusion, HSV full + HSV crop (final)', 0.919, None, 0.911, 0.908, 0.53),
], columns=['Classifier', 'Pipeline', 'CV F1', 'CV std', 'Test accuracy', 'Test F1', 'Far errors (%)'])

ABLATION = pd.DataFrame([
    ('A. ResNet50, full image', 0.893, '—', '15.2 M'),
    ('B. Crop only', 0.877, '−1.6', '15.2 M + 11.2 M'),
    ('C. A + crop fusion', 0.898, '+0.5', '30.4 M + 11.2 M'),
    ('D. A + HSV branch', 0.900, '+0.8', '15.2 M'),
    ('E. D + crop fusion', 0.903, '+1.0', '30.4 M + 11.2 M'),
    ('F. D + HSV-crop fusion (final)', 0.908, '+1.5', '30.4 M + 11.2 M'),
], columns=['Setting', 'Test F1', 'Δ F1 vs A (points)', 'Parameters'])

STAGE_RECALL = pd.DataFrame({
    'Stage': ['Immature', 'Khalal', 'Khalal with Rutab', 'Pre-Tamar', 'Tamar'],
    'ResNet50 full': [0.986, 0.883, 0.816, 0.876, 0.975],
    'Final system': [0.986, 0.917, 0.827, 0.944, 0.935],
    'CNN full': [0.930, 0.738, 0.599, 0.701, 0.850],
    'CropRipe CNN': [0.965, 0.805, 0.636, 0.735, 0.910],
})

MCNEMAR = pd.DataFrame([
    ('CNN: full → CropRipe', 278, 116, '< 0.0001', 'Yes'),
    ('ResNet50: full → crop only', 157, 207, '0.010', 'Yes (worse)'),
    ('ResNet50: full → CropRipe', 110, 94, '0.29', 'No'),
    ('ResNet50: full → HSV + plain crop fusion', 132, 102, '0.058', 'Borderline'),
    ('ResNet50: full → final system (HSV + HSV crop)', 137, 88, '0.001', 'Yes'),
], columns=['Comparison', 'Fixed', 'Broken', 'p-value', 'Significant'])

DETECTION = pd.DataFrame([
    ('YOLOv8s', 'Mai', 0.948, 0.648, 10.8),
    ('Faster R-CNN', 'Alhanouf', 0.928, 0.582, None),
    ('RetinaNet', 'Rahaf', 0.920, 0.595, None),
    ('SSD300', 'Jana', 0.889, 0.523, None),
], columns=['Model', 'Member', 'mAP@0.5', 'mAP@0.5:0.95', 'ms / image'])

SEGMENTATION = pd.DataFrame([
    ('DeepLabV3+', 'Rahaf', 0.796, 0.429, 0.613, 0.743),
    ('FCN', 'Jana', 0.799, 0.360, 0.580, 0.709),
    ('U-Net', 'Alhanouf', 0.790, 0.367, 0.578, 0.710),
    ('Mask R-CNN', 'Mai', 0.712, 0.306, 0.509, 0.650),
], columns=['Model', 'Member', 'IoU spikelets', 'IoU rachis', 'mIoU', 'mDice'])


def load_verification(root):
    """Per-model test results measured by the program, or None if the check has not run."""
    path = f'{root}/Shared_Group_Files/program/verification_results.csv'
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return None
    # "Method — Source (Member)" → separate columns
    parts = df['model'].str.extract(r'^(?P<Model>.+?) — (?P<Source>.+) \((?P<Member>[^)]+)\)$')
    return pd.concat([df, parts], axis=1)


# ------------------------------------------------------------------------------------------------
# Assignment 1: best model of each member (test set, rerun numbers saved with the weights)
A1_BEST = pd.DataFrame([
    ('Alhanouf', 'Variety (SODA)', 'HOG, SIFT · ANN / SVM / KNN · CNN', 'SVM + HOG', 0.842, 0.838),
    ('Mai', 'Variety (SODA)', 'LBP, ORB · ANN / SVM / KNN · CNN', 'SVM + LBP', 0.789, 0.788),
    ('Rahaf', 'Maturity (KSU)', 'HOG, SIFT · ANN / SVM / KNN · CNN', 'CNN with dropout', 0.622, 0.585),
    ('Jana', 'Maturity (KSU)', 'LBP, ORB · ANN / SVM / KNN · CNN', 'CNN without dropout', 0.749, 0.716),
], columns=['Member', 'Task', 'What was tried', 'Best model', 'Test accuracy', 'Test F1'])

# Assignment 2, per member. Classification on the SODA test split (38 images).
A2 = {
    'Alhanouf': {
        'cls': ('ResNet50', [('Transfer learning', 0.842, 0.838), ('Fine-tuned', 0.842, 0.838),
                             ('Improved', 0.895, 0.892)], 'Dropout 0.5 + callbacks', '0.943 ± 0.027'),
        'det': ('Faster R-CNN (ResNet50-FPN)', 0.928, 0.582, 'Two-stage: region proposals, then box refinement'),
        'seg': ('U-Net (ResNet34 encoder)', 0.578, 0.710, 'Encoder–decoder with skip connections'),
    },
    'Mai': {
        'cls': ('EfficientNetB0', [('Transfer learning', 0.789, 0.792), ('Fine-tuned', 0.789, 0.792),
                                   ('Improved', 0.842, 0.843)], 'Dropout 0.3', '0.938 ± 0.047'),
        'det': ('YOLOv8s', 0.948, 0.648, 'One-stage, anchor-free; fastest (10.8 ms / image)'),
        'seg': ('Mask R-CNN (ResNet50-FPN)', 0.509, 0.650, 'Instance masks merged into one label map'),
    },
    'Rahaf': {
        'cls': ('MobileNetV2', [('Transfer learning', 0.789, 0.783), ('Fine-tuned', 0.816, 0.808),
                                ('Improved', 0.816, 0.809)], 'Dropout 0.4', '0.905 ± 0.048'),
        'det': ('RetinaNet (ResNet50-FPN)', 0.920, 0.595, 'One-stage with focal loss'),
        'seg': ('DeepLabV3+ (ResNet50)', 0.613, 0.743, 'Atrous convolutions + decoder; best segmenter'),
    },
    'Jana': {
        'cls': ('DenseNet121', [('Transfer learning', 0.842, 0.836), ('Fine-tuned', 0.842, 0.836),
                                ('Improved', 0.868, 0.866)], 'Dropout 0.3', '0.900 ± 0.054'),
        'det': ('SSD300 (VGG16)', 0.889, 0.523, 'One-stage, multi-scale default boxes'),
        'seg': ('FCN (ResNet50)', 0.580, 0.709, 'Fully convolutional, upsampled scores'),
    },
}
