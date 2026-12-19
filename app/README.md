# Smart Date Palm – web app

Streamlit interface over the unified program (`../smartpalm`).

The app doubles as the presentation: the pages follow the order of the talk and each ends with
Previous / Next buttons.

| # | Page | Content |
| --- | --- | --- |
| 1 | Overview | Problem, datasets, team, final result |
| 2 | Assignment 1 | Best model of each member, why hand-crafted features fail on maturity |
| 3 | Assignment 2 | Group comparison charts, then one tab per member (classification, detection, segmentation) |
| 4 | Our contribution | CropRipe pipeline, modified ResNet50, comparison, ablation, McNemar, per-stage recall |
| 5 | Live demo | Test photo or upload; best model per task or all models of one task |
| 6 | Limitations & future work | |

## Run on Colab
1. Once: run `Make_Test_Samples.ipynb`. It copies test photos (true label in the file name) into `samples/`.
2. Open `Run_SmartPalm_App.ipynb`, choose a GPU runtime and run all cells. The last cell prints the public link.

## Files
```
app.py               entry point, page list
.streamlit/          theme and server settings
ui/engine.py         the only file that talks to smartpalm (paths, best model per task, caching)
ui/style.py          colours, CSS, sidebar
ui/components.py     cards, probability bars, legend
ui/results_data.py   numbers shown on the pages
ui/deck.py           page order and the Previous / Next buttons
assets/              figures (also used in the report)
views/               one file per page
```
