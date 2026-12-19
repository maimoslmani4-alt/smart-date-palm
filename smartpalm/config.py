"""
Where the weights live and the class names of each dataset.

Everything is read from the group folder on Google Drive. If the folder is mounted somewhere
else (for example a local copy), call set_root() before the first analyze().
"""
import os

ROOT = os.environ.get('SMARTPALM_ROOT', '/content/drive/MyDrive/CPCS432_Group1_SmartDatePalm')


def set_root(path):
    global ROOT
    ROOT = path


def path(rel):
    return os.path.join(ROOT, rel)


W = 'Shared_Group_Files/weights'
CROPRIPE = 'Shared_Group_Files/CropRipe'

# SODA, index -> name. All four members use this order (sorted folder names).
# Alhanouf's A1 calls the last class "Rutab", it is the same folder (Sukari Rutab).
SODA_CLASSES = ['Ajwa', 'Khalas', 'Medjool', 'Sagai', 'Sukkari']

# KSU maturity, Experiment-2 (sorted folder names = training labels)
KSU_FOLDERS = ['1_Immature-1', '4_Khalal', '5_Khalal with Rutab', '6_Pre-Tamar', '7_Tamar']
KSU_CLASSES = ['Immature', 'Khalal', 'Khalal with Rutab', 'Pre-Tamar', 'Tamar']

SEG_CLASSES = ['background', 'spikelets', 'rachis']

# detection score shown to the user (the value every member used in A2)
DET_CONF = 0.25
