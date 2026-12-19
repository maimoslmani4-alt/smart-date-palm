"""
Smart Date Palm – unified program (CPCS 432, Group 1).

Loads the A1 and A2 models of all four members and the CropRipe contribution, and runs them
on one image:

    import smartpalm
    smartpalm.set_root('/content/drive/MyDrive/CPCS432_Group1_SmartDatePalm')   # default on Colab
    rows = smartpalm.analyze('photo.jpg', task='maturity')
"""
from .config import set_root, SODA_CLASSES, KSU_CLASSES, SEG_CLASSES
from .registry import TASKS, MODELS
from .photo import Photo
from .analyze import analyze, analyze_batch, list_models
from .models import unload
from . import viz
