"""
One input image, decoded the way each member decoded it during training.

The same JPEG can give slightly different pixels depending on the library that opens it
(PIL, OpenCV, TensorFlow), and cv2.IMREAD_GRAYSCALE is not the same as converting RGB to gray.
So the photo keeps its original file bytes and every model asks for the decoding it was trained on.
A numpy array or PIL image is stored as a lossless PNG, so all decoders then agree.
"""
import io
import os
import numpy as np
import cv2
from PIL import Image, ImageOps


class Photo:
    def __init__(self, src, name=None):
        if isinstance(src, Photo):
            self.data, self.name = src.data, src.name
        elif isinstance(src, (str, os.PathLike)):
            with open(src, 'rb') as f:
                self.data = f.read()
            self.name = name or os.path.basename(str(src))
        elif isinstance(src, (bytes, bytearray)):
            self.data, self.name = bytes(src), name
        elif isinstance(src, Image.Image):
            self.data, self.name = _png(np.asarray(src.convert('RGB'))), name
        elif isinstance(src, np.ndarray):
            arr = src if src.ndim == 3 else np.stack([src] * 3, -1)
            self.data, self.name = _png(arr.astype(np.uint8)), name      # expects RGB
        else:
            raise TypeError(f'cannot read an image from {type(src)}')
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # --- decoders -------------------------------------------------------------------------------
    def pil(self):
        """PIL RGB, no EXIF rotation (Image.open(...).convert('RGB'))."""
        return self._get('pil', lambda: Image.open(io.BytesIO(self.data)).convert('RGB'))

    def pil_exif(self):
        """PIL RGB after applying the phone's EXIF rotation (Rahaf's A2)."""
        return self._get('pil_exif', lambda: ImageOps.exif_transpose(Image.open(io.BytesIO(self.data))).convert('RGB'))

    def cv_bgr(self):
        """cv2.imread equivalent, BGR uint8."""
        return self._get('bgr', lambda: cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_COLOR))

    def cv_rgb(self):
        return self._get('rgb', lambda: cv2.cvtColor(self.cv_bgr(), cv2.COLOR_BGR2RGB))

    def cv_gray(self):
        """cv2.imread(path, cv2.IMREAD_GRAYSCALE) equivalent."""
        return self._get('gray', lambda: cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_GRAYSCALE))

    def tf_rgb(self):
        """tf.io.decode_image, RGB uint8 tensor (Jana's A1 CNN pipeline)."""
        import tensorflow as tf
        return self._get('tf', lambda: tf.io.decode_image(self.data, channels=3, expand_animations=False))

    def display(self):
        """What the user should see: upright RGB array."""
        return np.asarray(self.pil_exif())


def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    return buf.getvalue()


def as_photos(images):
    if isinstance(images, (list, tuple)):
        return [Photo(i) for i in images]
    return [Photo(images)]
