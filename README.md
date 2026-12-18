# Surface Defect Inspection and Quality Analytics

A computer-vision project that detects surface defects on manufactured steel parts and turns the detections into quality metrics used in lean manufacturing: defect rate, first-pass yield, and a Pareto analysis of defect types.

> **Status:** First complete run, 18 Dec 2026. Every number in the Results section comes from the run described there (YOLOv8n, 100 epochs, 320 px, CPU only).

## Why this project

In manufacturing, visual inspection decides whether a part passes or is scrapped or reworked. This project shows the full path from an image to a quality decision to a management view of where losses come from. It uses a public dataset, so it makes no claim about real factory data.

## What it does

1. Trains a YOLO detector on a public surface-defect dataset.
2. Runs inspection on a batch of held-out images and marks each part pass or fail.
3. Computes quality metrics: defect rate, first-pass yield (FPY), and defects per class. When the true status of each part is known, it also reports the escape rate (defective parts passed) and the false reject rate (good parts failed).
4. Draws a Pareto chart that shows which defect types cause most of the defects.
5. Serves everything in a Streamlit dashboard, including single-image upload inspection and a live pass/fail threshold slider.

## Dataset

**NEU-DET** (Northeastern University surface defect database for hot-rolled steel strips): 1,800 grayscale images, 200x200 px, 300 per class, 4,189 labelled boxes in 6 classes: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.

- Annotations are in Pascal VOC XML. The conversion script writes YOLO-format labels.
- Download the dataset from its original source and check its license terms before use (it is released for academic research). Do not commit the images to the repository. Put the images and XML files anywhere under `data/raw/`; the converter finds them recursively.

## Project structure

```
surface-defect-inspection/
  data/                   # raw and converted data (not committed)
  src/
    common.py             # class list and shared helpers
    convert_voc_to_yolo.py
    split_dataset.py      # stratified train/val/test split, writes data.yaml
    train.py
    evaluate.py           # writes outputs/eval_metrics.json
    make_clean_crops.py   # builds defect-free images for realistic pass/fail
    inspect_batch.py      # runs the model, writes detections.csv
    quality_metrics.py    # defect rate, FPY, Pareto, escapes and false rejects
  app/
    dashboard.py          # Streamlit app
  tests/
    test_quality_metrics.py
  outputs/                # results from the run below (eval, Pareto, summary)
  requirements.txt
  README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

These are the exact commands used for the results below.

```bash
# 1. Convert annotations and split (train/val/test, fixed seed, stratified by class)
python src/convert_voc_to_yolo.py --src data/raw --dst data/yolo
python src/split_dataset.py --src data/yolo --seed 42 --val 0.15 --test 0.15

# 2. Train (CPU run; on a GPU use --device 0 and consider --imgsz 640)
python src/train.py --model yolov8n.pt --epochs 100 --imgsz 320 --device cpu

# 3. Evaluate on the held-out test split
python src/evaluate.py --weights runs/train/weights/best.pt --device cpu

# 4. Build defect-free crops from the test split, inspect the batch, compute quality metrics
python src/make_clean_crops.py --images data/yolo/test/images --labels data/yolo/test/labels --dst data/clean_test --min-size 64
python src/inspect_batch.py --weights runs/train/weights/best.pt --images data/yolo/test/images --clean-images data/clean_test
python src/quality_metrics.py --detections outputs/detections.csv --conf 0.25

# 5. Launch the dashboard
streamlit run app/dashboard.py
```

`inspect_batch.py` records every detection down to confidence 0.05, so `quality_metrics.py` and the dashboard can apply any stricter pass/fail threshold without running the model again.

## Quality metrics

A part is **fail** if the model reports at least one detection at or above the confidence threshold, and **pass** otherwise.

| Metric | Definition |
|---|---|
| Defect rate | failed parts / total parts inspected |
| First-pass yield (FPY) | passed parts / total parts inspected |
| Defects per class | count of detections of each class |
| Pareto | classes sorted by defect count, with cumulative percentage |
| Escape rate | defective parts that passed / all defective parts |
| False reject rate | good parts that failed / all good parts |

Every NEU-DET image contains a defect, so a batch of NEU-DET images alone always has a true defect rate of 100%. To get realistic pass/fail behaviour, `make_clean_crops.py` takes the largest square in each test image that does not overlap any labelled box (4 px margin, at least 64 px a side) and resizes it to 200x200. This gave 183 "good" parts from the 270 test images (the other 87 had no free square that large).

## Results

### Training run

| Setting | Value |
|---|---|
| Model | YOLOv8n (3.1M parameters), COCO-pretrained |
| Image size | 320 |
| Epochs | 100 (best weights at epoch 99) |
| Batch / seed | 16 / 42 |
| Augmentation | Ultralytics defaults plus vertical flip 0.5 |
| Split | 1,260 train / 270 val / 270 test, stratified by class |
| Hardware | 4-core CPU, no GPU; about 96 minutes |
| Inference | about 10 ms per image on that CPU |

Best validation mAP@0.5 was 0.772 (mAP@0.5:0.95 0.458).

### Detection (held-out test split, 270 images, 604 boxes)

| Metric | Value |
|---|---|
| mAP@0.5 | 0.743 |
| mAP@0.5:0.95 | 0.441 |
| Precision | 0.689 |
| Recall | 0.715 |

### Per-class AP

| Class | AP@0.5 |
|---|---|
| crazing | 0.356 |
| inclusion | 0.869 |
| patches | 0.938 |
| pitted surface | 0.827 |
| rolled-in scale | 0.516 |
| scratches | 0.949 |

Crazing and rolled-in scale are the hard classes. Both are diffuse textures whose box extent is ambiguous, which is a known weakness of box-based detectors on NEU-DET.

### Quality analytics (inspection batch)

Batch: 270 defective test images plus 183 defect-free crops. Pass/fail threshold: confidence 0.25.

| Metric | Value |
|---|---|
| Parts inspected | 453 (270 defective, 183 defect-free) |
| Defect rate | 87.0% (394 failed) |
| First-pass yield | 13.0% (59 passed) |
| True defect rate of the batch | 59.6% (270 / 453) |
| Top defect class by count | inclusion (186 of 777 detections) |
| Escape rate | 3.7% (10 of 270 defective parts passed) |
| False reject rate | 73.2% (134 of 183 good parts failed) |
| Pass/fail accuracy | 68.2% |

**Pareto (threshold 0.25, 777 detections)**

| Class | Count | % | Cumulative % |
|---|---|---|---|
| inclusion | 186 | 23.9 | 23.9 |
| patches | 171 | 22.0 | 45.9 |
| pitted surface | 159 | 20.5 | 66.4 |
| scratches | 109 | 14.0 | 80.4 |
| rolled-in scale | 95 | 12.2 | 92.7 |
| crazing | 57 | 7.3 | 100.0 |

![Pareto chart](outputs/pareto.png)

Four classes make up 80% of detections, so the distribution is fairly flat. That is expected: NEU-DET is balanced at 300 images per class, so this Pareto reflects how many boxes per image each class tends to have and how often the model fires on it, not a real production loss profile.

**Threshold trade-off (same batch)**

| Threshold | Defect rate | FPY | Escape rate | False reject rate | Accuracy |
|---|---|---|---|---|---|
| 0.10 | 94.9% | 5.1% | 0.0% | 87.4% | 64.7% |
| 0.25 | 87.0% | 13.0% | 3.7% | 73.2% | 68.2% |
| 0.40 | 74.4% | 25.6% | 14.8% | 58.5% | 67.5% |
| 0.50 | 65.6% | 34.4% | 22.2% | 47.5% | 67.5% |
| 0.60 | 58.5% | 41.5% | 29.3% | 40.4% | 66.2% |
| 0.70 | 48.3% | 51.7% | 44.1% | 37.2% | 58.7% |

**What this says.** The detector rarely lets a defective part through at 0.25 (3.7% escapes), but it fails most of the defect-free crops, so the measured defect rate (87%) is well above the true rate (59.6%). No single threshold fixes both: raising it trades escapes for false rejects. Three causes, in likely order of size:

1. The model never saw a defect-free image in training, so it has no notion of "clean steel".
2. The clean crops come from images that contain defects. NEU-DET labels are not exhaustive, and crops from patches, pitted surface and rolled-in scale images (89 to 94% false rejects) often still show the same texture. Crops from inclusion and scratches images, which are cleaner, had 50% and 64% false rejects.
3. Crops are scaled up from as little as 64 px, which changes the texture scale.

The most direct fix is to add defect-free crops from the training split to training as background images, then repeat this inspection.

## Tests

`tests/test_quality_metrics.py` checks the metric functions on small hand-made detection tables, including edge cases: no detections, all failures, tied class counts, an empty table, the inclusive threshold, and the escape and false reject counts.

```bash
pytest
```

7 tests, all passing.

## Limitations

- The dataset is public, small, and collected under controlled imaging conditions. Results will not transfer directly to a real production line.
- The defect-free parts are crops of defective images, not a real clean-surface set, and some of them likely contain unlabelled defects. Treat the false reject rate as an upper bound with that caveat.
- The images are grayscale steel strips, not aerospace parts. The workflow is relevant to surface inspection in aerospace, but this project makes no claim about aerospace data.
- Pass/fail depends on the confidence threshold. A real deployment needs a threshold chosen against the cost of a missed defect versus a false alarm.
- Trained once, on CPU, at 320 px. No seed repeats, so the numbers carry run-to-run variance of unknown size.
- The detector has not been validated for safety-critical use.

## Possible extensions

- Train with defect-free background images and re-measure the false reject rate.
- Add an LLM step that explains defect trends in plain English, with a check that every number it quotes matches the computed metrics.
- Compare YOLO against an anomaly-detection approach (for example, on MVTec AD) for cases with few labelled defects.
- Export the model to ONNX and benchmark inference latency.
- Add an active-learning loop that surfaces low-confidence images for relabelling.

## Tech stack

Python, PyTorch, Ultralytics YOLO, OpenCV, pandas, Matplotlib, Streamlit, Pytest.
