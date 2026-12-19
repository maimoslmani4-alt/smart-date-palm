# Smart Date Palm – unified program (Part B)

One Python package, `smartpalm`, that loads the A1 and A2 models of all four members and the
CropRipe contribution, and runs them on an image.

```python
import sys; sys.path.insert(0, '/content/drive/MyDrive/CPCS432_Group1_SmartDatePalm/Shared_Group_Files/program')
import smartpalm

rows = smartpalm.analyze('photo.jpg', task='maturity')      # every available model of the task
for r in rows:
    print(r['name'], r.get('label'), r.get('confidence'), r.get('time_ms'))
```

Tasks: `variety` (SODA), `maturity` (KSU), `detection` (Deglet Nour), `segmentation` (Medjool).
`smartpalm.list_models(task)` lists the models with a flag for missing weights;
`analyze(..., models=[ids])` runs only the ticked ones.

What each result holds:

| task | fields |
|---|---|
| variety / maturity | `label`, `confidence` (None for SVM), `probs`; CropRipe also `parts` (full image / crop), `crop_box` |
| detection | `boxes` (x1, y1, x2, y2), `scores`, `count`, `image` |
| segmentation | `mask` (0 background, 1 spikelets, 2 rachis), `percent`, `image` |

`smartpalm.viz.draw_boxes()` and `smartpalm.viz.overlay_mask()` draw the results.

## Files

| file | content |
|---|---|
| `config.py` | group folder path, class names |
| `registry.py` | the list of all models: task, member, weight files, preparation |
| `photo.py` | keeps the image bytes and decodes them the way each member did (PIL, OpenCV, TF) |
| `features.py` | HOG / SIFT / LBP / ORB, copied from each A1 notebook |
| `prep.py` | input preparation of every Keras classifier |
| `models.py` | loading (once, then cached) and running the models; CropRipe; detection; segmentation |
| `analyze.py` | `analyze()`, `analyze_batch()`, `list_models()` |

`SmartPalm_Check_All_Models.ipynb` runs every model on its test set and compares the result with
the number saved when it was trained.

Needs: tensorflow, torch, torchvision, scikit-learn, scikit-image, opencv, ultralytics,
segmentation-models-pytorch (all on Colab after `pip install ultralytics segmentation-models-pytorch`).
