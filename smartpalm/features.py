"""
Hand-crafted features of A1, copied from each member's notebook.

Each function takes a Photo and returns the raw feature vector (before the scaler). Image size,
gray conversion and histogram normalisation follow the original code exactly, because the saved
scaler and classifier only make sense for features computed the same way.
For SIFT and ORB the K-Means vocabulary that was fitted on the training set is passed in.
"""
import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray

_sift = None
_orb = {}


def _get_sift():
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create()
    return _sift


def _get_orb(**kw):
    key = tuple(sorted(kw.items()))
    if key not in _orb:
        _orb[key] = cv2.ORB_create(**kw)
    return _orb[key]


def _bovw(desc, kmeans, n_words, dtype=np.float64):
    # word counts divided by the number of descriptors; an image without keypoints stays all zeros
    hist = np.zeros(n_words, dtype=dtype)
    if desc is not None and len(desc) > 0:
        words = kmeans.predict(desc.astype(np.float32))
        hist = np.bincount(words, minlength=n_words).astype(dtype)
        hist = hist / hist.sum()
    return hist


# ---------------- Alhanouf (SODA) ----------------
# PIL RGB resized to 128, then cv2 RGB -> gray
def _alhanouf_gray(photo):
    rgb = np.array(photo.pil().resize((128, 128)))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def alhanouf_hog(photo, assets):
    return hog(_alhanouf_gray(photo), orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm='L2-Hys')


def alhanouf_sift(photo, assets):
    _, desc = _get_sift().detectAndCompute(_alhanouf_gray(photo), None)
    return _bovw(desc, assets['kmeans'], 100)


# ---------------- Mai (SODA) ----------------
def _mai_rgb(photo):
    return np.array(photo.pil().resize((128, 128)))


def mai_lbp(photo, assets, grid=4, P=8, R=1):
    # uniform LBP, one 10-bin density histogram per cell of a 4 x 4 grid -> 160 values
    gray = (rgb2gray(_mai_rgb(photo)) * 255).astype('uint8')
    lbp = local_binary_pattern(gray, P, R, 'uniform')
    h, w = lbp.shape
    ch, cw = h // grid, w // grid
    feat = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
            hist, _ = np.histogram(cell, bins=np.arange(0, P + 3), density=True)
            feat.extend(hist)
    return np.array(feat)


def mai_orb(photo, assets):
    # the 128 image is enlarged to 256 so ORB finds enough keypoints
    img = cv2.resize(_mai_rgb(photo), (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, desc = _get_orb(nfeatures=500, fastThreshold=5).detectAndCompute(gray, None)
    return _bovw(desc, assets['kmeans'], 100)


# ---------------- Rahaf (KSU) ----------------
# cv2.imread -> RGB -> cv2.resize 128 -> gray
def _rahaf_gray(photo):
    rgb = cv2.resize(photo.cv_rgb(), (128, 128))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def rahaf_hog(photo, assets):
    return hog(_rahaf_gray(photo) / 255.0, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def rahaf_sift(photo, assets):
    _, desc = _get_sift().detectAndCompute(_rahaf_gray(photo), None)
    return _bovw(desc, assets['kmeans'], 100, dtype=np.float32)


# ---------------- Jana (KSU) ----------------
# cv2.imread(path, IMREAD_GRAYSCALE) -> cv2.resize 128
def _jana_gray(photo):
    return cv2.resize(photo.cv_gray(), (128, 128))


def jana_lbp(photo, assets):
    lbp = local_binary_pattern(_jana_gray(photo), P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(11), range=(0, 10))
    hist = hist.astype(np.float32)
    hist /= hist.sum() + 1e-8
    return hist


def jana_orb(photo, assets):
    _, desc = _get_orb(nfeatures=500).detectAndCompute(_jana_gray(photo), None)
    return _bovw(desc, assets['kmeans'], 100, dtype=np.float32)


FEATURES = {
    'alhanouf_hog': alhanouf_hog, 'alhanouf_sift': alhanouf_sift,
    'mai_lbp': mai_lbp, 'mai_orb': mai_orb,
    'rahaf_hog': rahaf_hog, 'rahaf_sift': rahaf_sift,
    'jana_lbp': jana_lbp, 'jana_orb': jana_orb,
}
