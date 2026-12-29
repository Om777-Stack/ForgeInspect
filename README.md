# ForgeInspect: steel surface defect detection

A YOLOv8 object detector for hot-rolled steel surface defects. It finds and labels six defect types on the NEU-DET dataset: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.

This repo holds the training and evaluation pipeline, the trained weights, the exact data split and the results. It also holds a live webcam app and a detailed-analysis tool. A web dashboard around the model (inspection logs, defect analytics, PDF reports) is being rebuilt and is not part of this repo yet.

## Quick start

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Om777-Stack/ForgeInspect/blob/main/demo.ipynb)

Try it in the browser with the link above, or run it locally:

```
git clone https://github.com/Om777-Stack/ForgeInspect
cd ForgeInspect
pip install -r requirements.txt
python predict.py path/to/steel_image.jpg
```

The boxed image is saved in `predictions/`. The model was trained on NEU-DET lab images and may miss defects in ordinary photos (see [Limitations](#limitations)).

![Validation predictions](results/train-8/val_batch0_pred.jpg)

## Results

Released model: `weights/best.pt` (YOLOv8s, 11.1M parameters, 22.5 MB). Numbers below come from re-running `yolo val` on this exact file.

| Set | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Validation | 370 | 900 | 0.704 | 0.694 | 0.726 | 0.378 |
| Held-out test | 30 | 53 | 0.800 | 0.597 | 0.771 | 0.468 |

The held-out images were never used for training or for choosing the checkpoint. There are only 30 of them, so the held-out row is a rough check and carries less weight than the validation row.

Speed on an RTX 3050 6GB laptop GPU: about 14 to 15 ms of model inference per image, about 18 ms end to end (batch of 8 during validation, 640 px input).

### Per class (validation set)

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| crazing | 67 | 160 | 0.512 | 0.348 | 0.406 | 0.144 |
| inclusion | 82 | 207 | 0.775 | 0.763 | 0.792 | 0.369 |
| patches | 79 | 218 | 0.772 | 0.844 | 0.884 | 0.527 |
| pitted_surface | 54 | 76 | 0.926 | 0.750 | 0.876 | 0.540 |
| rolled-in_scale | 54 | 120 | 0.495 | 0.579 | 0.534 | 0.227 |
| scratches | 70 | 119 | 0.747 | 0.882 | 0.865 | 0.460 |

### Per class (held-out test, 53 instances)

| Class | Instances | mAP50 |
|---|---|---|
| crazing | 6 | 0.443 |
| inclusion | 14 | 0.840 |
| patches | 10 | 0.895 |
| pitted_surface | 7 | 0.900 |
| rolled-in_scale | 13 | 0.683 |
| scratches | 3 | 0.863 |

Scratches has 3 instances and crazing has 6, so those two rows say very little. Plots for the training run are in `results/train-8/` (confusion matrix, precision/recall/F1 curves, `results.png`).

![Normalized confusion matrix](results/train-8/confusion_matrix_normalized.png)

## Limitations

- **Crazing and rolled-in scale are weak.** Validation mAP50 is 0.41 and 0.53. On the held-out set, recall for crazing is 0.17.
- **Boxes are loose.** mAP50 is 0.726 but mAP50-95 is 0.378, so the detector finds most defects but does not localise them tightly.
- **The validation set picked the checkpoint.** Early stopping and best-epoch selection used it, so the validation score is slightly optimistic. Only the held-out set is untouched.
- **One run per configuration.** No repeated seeds and no cross-validation, so I have no estimate of run-to-run variation.
- **It does not transfer to real-world photos.** I tried three stock photos of heavily scratched metal. At confidence 0.25 the model detected nothing. At confidence 0.05 it produced a few boxes near the image edges, all labelled "patches", none "scratches". Three images are too few to measure anything. My guess is that NEU-DET scratches are isolated lines on a clean background, while dense real scratching looks more like the "patches" texture, and that augmenting the same lab images cannot fix that. Testing this needs labelled real-world images.

## Live webcam app

`forgeinspect_app.py` runs the detector on a webcam feed in a desktop window built with customtkinter. It has three modes:

- **Capture:** P captures a frame, S saves it, R retakes it.
- **Video:** record a clip or analyse an existing video file.
- **Live:** detect on the live feed without saving anything.

You can drag a rectangle on the video to set the inspection zone. A small steel / not-steel classifier (the "gate") switches detection off when no steel plate is in view. When a saved capture contains defects, the app writes a one-page report as PNG and PDF.

Setup on Windows, the only system I tested:

```
pip install -r requirements.txt
python forgeinspect_app.py
```

The app uses the weights in `weights/`. If you train your own, files under `runs/` take priority. Camera 1 is the USB webcam on my laptop. Pick yours in the camera dropdown.

## Real-photo fine-tune (train-real2)

train-8 learned from NEU-DET alone, and it drew defect boxes on almost any object under the camera. For train-real2 I started from train-8 and added my own webcam photos: 152 steel photos (80 labelled, 1,675 boxes) and about 200 photos of other objects, used as background images with empty label files. Settings: AdamW, lr0 0.001, batch 4, up to 80 epochs with early stopping (patience 20).

| Check | train-8 | train-real2 |
| ----- | ------- | ----------- |
| NEU-DET validation mAP50 | 0.726 | 0.706 |
| Mixed validation (NEU-DET + my photos) mAP50 | not run | 0.527 |
| Boxes on 42 fresh non-steel photos, conf 0.25 | not measured on this set | 4 of 22 photos (18.2%) with LED off, 7 of 20 (35.0%) with LED on |

Keep these limits in mind when you read the table:

- I took all 42 test photos with one webcam, so the sample is small. The LED-on false boxes were all labelled "scratches".
- The earlier 94% figure for train-8 came from a different set of non-steel photos, so the two numbers cannot be compared.
- I have not measured recall on real steel yet. A higher confidence threshold hides false boxes and can hide real scratches too.
- My photos stay out of this repo.

## Detailed analysis

After a capture, the app can run a slower analysis on that one frame in the background. The code lives in `detail_analysis.py` and `detail_ui.py`, and `python run_detail.py` starts the app with it switched on. Two parts work together:

- **Model passes.** The model runs 12 passes over the frame: 4 versions of the picture (original, contrast-enhanced, brighter, darker) at full frame, plus 4 overlapping tiles of the original and the contrast-enhanced version. Low-confidence boxes from all passes merge into one box per defect. A box is "sure" when its confidence reaches 0.30 or when 3 passes agree. Every other box is "possible".
- **Image filters.** Small dark blobs become pit candidates, long thin lines become scratch candidates, and a warm-coloured stain (rust or brown) becomes one big patch block. A filter box that overlaps a model box of the same class is marked AI+CV.

The preview draws pits in dark red, scratches in pink and the patch in green, with the counts in a header line. The app saves the preview as a PNG and the boxes as a CSV in `demo_captures/detailed/`.

![Detailed analysis on six webcam frames, filters only](docs/example_new_style.jpg)

What to keep in mind:

- I have no ground truth for these boxes, and the header says "unverified".
- I tuned the filter thresholds on 7 webcam images. The examples on this page show the filters with the model switched off.
- The patch filter finds warm-coloured stains. Grey or dark patches depend on the model alone.
- On scratched bright metal, the pit filter also boxes surface texture. The Sensitivity setting (Low, Normal, High) in the app scales the filter thresholds.
- Scratch boxes are upright rectangles, so a diagonal scratch gets a loose box. A white centre line shows where the scratch runs.
- I have not timed the model passes.

![Detailed analysis on one webcam frame, filters only](docs/example_screenshot_final.jpg)

## Experiment history

| Run | Model | Data | mAP50 | Notes |
|---|---|---|---|---|
| train-4 | YOLOv8n | old 800 / 200 split | 0.740 | Earlier baseline on a 200-image validation set. Different split, not comparable to train-8. Weights are not in this repo. |
| train-6 | YOLOv8m | about 800 images | 0.693 | Overfit. |
| train-7 | - | - | - | Crashed in epoch 3 (see Environment). No checkpoint. |
| **train-8** | **YOLOv8s** | **1370 / 370 / 30** | **0.726 val, 0.771 held-out** | Released. Stopped early: best epoch 111, 161 epochs total, 3.2 hours. |

Settings for train-8 are in `results/train-8/args.yaml`. The main ones: `imgsz=640`, `batch=8`, `patience=50`, `degrees=5`, `scale=0.2`, `mosaic=0.5`, `hsv_h=0.02`, `hsv_s=0.5`, `hsv_v=0.5`, `workers=4`.

I changed model size, split and augmentation between runs, so I can't say which change caused which difference in the table.

## Reproduce

### Environment

Python 3.10, ultralytics 8.4.116, torch 2.5.1 (CUDA 12.1 build), Windows.

```
pip install -r requirements.txt
```

Two problems I hit, in case you do too:

- `opencv-python` 5.x crashes ultralytics' colour augmentation (`cvtColor` error). `requirements.txt` pins `<5`.
- `workers=8` ran out of memory in the dataloader on Windows. `workers=4` was stable.

### Data

The dataset is not in this repo. Get NEU-DET (Song and Yan, Northeastern University) yourself. The copy I used had 1,770 images (commonly cited as 1,800). Merge its train and validation folders into one `IMAGES/` folder and one `ANNOTATIONS/` folder (Pascal VOC XML) in the repo root.

```
python src/convert.py
```

This converts the labels to YOLO format and rebuilds the same split I trained on, using the file lists in `splits/`. It writes `yolo_dataset/` and `held_out_test/`, and refuses to run if either already exists.

### Train

```
yolo detect train data=yolo_dataset/dataset.yaml model=yolov8s.pt imgsz=640 epochs=300 patience=50 batch=8 device=0 degrees=5 scale=0.2 mosaic=0.5 hsv_h=0.02 hsv_s=0.5 hsv_v=0.5 workers=4
```

Training on a GPU is not bit-for-bit repeatable, so expect small differences.

### Evaluate the released weights

```
yolo detect val model=weights/best.pt data=yolo_dataset/dataset.yaml split=val
yolo detect val model=weights/best.pt data=yolo_dataset/dataset.yaml split=test
```

### Predict on your own images

```
yolo detect predict model=weights/best.pt source=path/to/images conf=0.25
```

## Repo layout

```
weights/best.pt              released model (train-8, NEU-DET only)
weights/real2_best.pt        train-real2 (fine-tuned with my webcam photos)
weights/gate_best.pt         steel / not-steel classifier for the live app
splits/                      file lists for train / val / held-out test
predict.py                   run the released model on images
demo.ipynb                   browser demo (Google Colab)
tests/                       smoke tests
src/convert.py               VOC XML to YOLO conversion and split
forgeinspect_app.py          live webcam app
detail_analysis.py           detailed analysis (model passes + image filters)
detail_ui.py                 adds the detailed-analysis panel to the app
run_detail.py                starts the app with detailed analysis
gate_tools.py                gate helper (diag / shoot / train / use)
tools/                       label_steel.py, prepare_steel_data.py, grab_photos.py, check_rejects.py
results/train-8/             args, metrics, curves, confusion matrices, sample predictions
results/train-real2/         args and curves of the fine-tune run
docs/                        example images
requirements.txt
```

## Next

- Measure recall on labelled real steel photos before I change any confidence threshold.
- Test the detailed analysis on labelled real-world images to get its precision and recall.
- Rebuild the inspection dashboard (detection logs, defect distribution, severity, report export).
- Repeat training with several seeds to get a spread on the scores.

## Data and license

NEU-DET: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", Applied Surface Science, 285, 2013.

Code and weights are released under AGPL-3.0, the same license as Ultralytics YOLO, which they build on.

Author: Om Bagal, COEP Technological University, Pune.
