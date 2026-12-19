"""
Input preparation for the Keras classifiers, one function per training pipeline.
Each returns one float32 array (H, W, 3) ready to be stacked into a batch.
"""
import numpy as np
import cv2


def soda_128(photo):
    # Alhanouf and Mai A1 CNN: PIL RGB resized to 128, pixels / 255
    return np.array(photo.pil().resize((128, 128)), dtype=np.float32) / 255.0


def ksu_cv_128(photo):
    # Rahaf A1 CNN: cv2.imread -> RGB -> cv2.resize 128, pixels / 255
    return cv2.resize(photo.cv_rgb(), (128, 128)).astype(np.float32) / 255.0


def ksu_tf_128(photo):
    # Jana A1 CNN: tf decode -> tf.image.resize 128 (bilinear) -> / 255
    import tensorflow as tf
    img = tf.image.resize(photo.tf_rgb(), (128, 128))
    return (tf.cast(img, tf.float32) / 255.0).numpy()


def soda_224(photo):
    # ResNet50 (Alhanouf) and EfficientNetB0 (Mai): pixels stay 0-255, the model normalises inside
    return np.array(photo.pil().resize((224, 224)), dtype=np.float32)


def soda_224_densenet(photo):
    # DenseNet121 (Jana): preprocess_input is applied here, it is not part of the saved model
    from tensorflow.keras.applications.densenet import preprocess_input
    u8 = np.asarray(photo.pil().resize((224, 224)), dtype=np.uint8)
    return preprocess_input(u8.astype(np.float32))


def soda_224_mobilenet(photo):
    # MobileNetV2 (Rahaf): EXIF rotation fixed, bilinear resize, 0-255 (Rescaling is inside the model)
    from PIL import Image
    return np.asarray(photo.pil_exif().resize((224, 224), Image.BILINEAR), dtype=np.float32)


PREP = {
    'soda_128': soda_128, 'ksu_cv_128': ksu_cv_128, 'ksu_tf_128': ksu_tf_128,
    'soda_224': soda_224, 'soda_224_densenet': soda_224_densenet, 'soda_224_mobilenet': soda_224_mobilenet,
}
