# Coursework Guide (FCVG101): Fine-Tuning YOLOv8n on UA-DETRAC Traffic CCTV

This guide covers the whole FCVG101 coursework for application area **B, Object Detection** (vehicle detection in traffic CCTV), and for every part it explains what to do and why. It builds on the zero-shot baseline you already have (`zero_shot_baseline.ipynb`, `results/baseline_report.md`).

## Overview

### What the brief asks for, and where it is in this guide

| Brief | Points | What must be shown | Where |
|---|---:|---|---|
| **Task 1**: Image data processing and representation | 30 | dataset description, annotation format, class distribution, data-quality issues, a split that prevents leakage, a complete pipeline, an augmentation and preprocessing study, image representation, **a baseline and at least 2 alternative configurations** | Steps 3–4 (notebook `finetune_yolo_uadetrac.ipynb`) |
| **Task 2**: Model development, evaluation and inference | 50 | justified model and training strategy, **a baseline and at least 2 controlled configurations from Task 1 (one factor at a time)**, all training settings, held-out test metrics, a comparison table, visualisations, error analysis, **an inference demo on an unseen sample** | Steps 5–8 (same notebook) |
| **Task 3A**: Camera geometry and classical processing | 10 | calibration or geometric correction; filtering, frequency domain, gradients, interest points | Step 10 (notebook `task3_classical_cv.ipynb`) |
| **Task 3B**: Depth or motion | 10 | optical flow between two consecutive frames (chosen here) | Step 10 |
| Submission | — | a PDF report, and a ZIP of the code (**5 MB limit**) with **links** to the trained weights | Steps 9 and 11 |

The brief estimates about 60 hours of work. The time budget is at the end of this overview.

### Starting point: the zero-shot reference

| Zero-shot, fair protocol (UA-DETRAC test, 40 videos) | YOLOv8n | YOLO11n |
|---|---:|---:|
| mAP50 (boxes, class-agnostic) | 0.875 | 0.880 |
| **mAP50-95** (box tightness) | **0.598** | **0.607** |
| AP_small (640 px) | 0.215 | 0.226 |
| AP_small at night | 0.067 | 0.079 |
| AP_small (960 px, still zero-shot) | 0.288 | 0.311 |
| Class-aware AP50 for "others" (as COCO truck) | 0.511 | 0.481 |
| Label accuracy on found "others" | 44.8% | 52.0% |
| **Balanced label accuracy** (car, bus, others) | **79.8%** | **81.5%** |
| Van | cannot be named (COCO has no van class) | same |

The zero-shot models are the **reference (R0)**. They are not trained, so the report gives their inference settings (conf 0.001, NMS IoU 0.7, max 300 detections, 640 or 960 px, COCO vehicle classes only), not training settings.

### Research question and hypotheses

**Research question.** How much does adapting a COCO-pretrained YOLOv8n to fixed traffic CCTV improve its two outputs, the **boxes** and the **labels** (car, bus, van, others)? Which *data-processing* choices drive that gain?

- **H1 (fine-tuning):** fine-tuning on UA-DETRAC's training videos raises class-agnostic mAP50-95 above the zero-shot 0.598, and it makes vans nameable for the first time.
- **H2 (augmentation, Task 1):** augmentation designed for CCTV (darker scenes, rain, blur, compression, occlusion) beats the default policy, and both beat no augmentation. The gain should be largest at night and in rain.
- **H3 (resizing, Task 1):** training at the native 960 px width raises AP_small more than any augmentation change does.
- **H4 (enhancement, optional):** contrast enhancement with CLAHE helps night frames.

### The configurations (Task 1 defines them, Task 2 trains and compares them)

Every configuration changes **one factor** compared with C0. Everything else stays the same: training and validation videos, frame step, model, optimizer, epochs, seed and the evaluation code.

| ID | Factor changed | Setting | Answers |
|---|---|---|---|
| **C0 Baseline** | — | YOLOv8n, COCO weights, full fine-tune, 4 classes, 640 px, Ultralytics' default augmentation | H1 (against R0) |
| C1 | augmentation | **none** | H2 |
| C2 | augmentation | **CCTV-tailored**: the default policy plus darker brightness and contrast, synthetic rain, motion and Gaussian blur, JPEG compression, and occlusion patches (CoarseDropout, the detection version of random erasing) | H2 |
| C3 | resizing | C0 at **960 px** (the native frame width) | H3 |
| C4 (optional) | enhancement | CLAHE applied to **training and test** frames | H4 |
| C0 seeds 1 and 2 | random seed | the same as C0 | how much results move from training randomness alone |
| X1–X3 (optional) | model / labels / training strategy | YOLO11n; single class; backbone frozen | generality, the cost of learning labels, forgetting |

### Metrics

All metrics use the 40 UA-DETRAC test videos and the same fair protocol as the baseline: raw frames, ignored regions filtered after inference, and 95% bootstrap CIs computed by resampling whole videos.
- **Boxes, primary:** class-agnostic mAP50-95.
- **Boxes, secondary:** mAP50, mAP75, AP_small and recall@300.
- **Labels:** class-aware AP per class (car, bus, van, others), balanced label accuracy and the confusion matrix.
- **Also:** per-weather results and speed (FPS).

### Deliverables

These are written to `results/finetune/`:
- **Task 1:**
  - `dataset_stats_by_video.csv`
  - `split_check.png`
  - `train_label_check_*.png`
  - `processing_preview.png`
  - `feature_maps_zeroshot.png` and `feature_maps_finetuned.png`
  - `augmented_batches.png`
- **Task 2:**
  - `finetune_results.csv`
  - `comparisons.csv` and `comparisons_by_weather.csv`
  - `label_results.csv`, `label_accuracy.csv` and `label_comparisons.csv`
  - `seed_spread.csv`
  - `speed.csv`
  - the figures `configs_bar.png`, `weather_bar.png`, `training_curves.png`, `confusion_zeroshot_vs_best.png`, `qualitative_small.png`, `failure_gallery.png` and `inference_demo.png`
  - optionally `forgetting_coco.csv`
- **Task 3:** `results/task3/*.png`.
- **Submission:** `configs/*.yaml`, `weights_to_share/` and `submission_code.zip`.

### Time budget (the brief's ~60 h)

| Block | Hours | Note |
|---|---:|---|
| Task 1: statistics, split, conversion, configurations, figures | 14 | Steps 1–4 |
| Task 2: smoke test, training supervision, evaluation, error analysis, demo | 22 | the GPU training itself runs overnight and is not counted |
| Task 3: A about 5 h, B about 3 h | 8 | Step 10 |
| Report, ZIP, weight links | 14 | Steps 9 and 11 |
| Buffer | 2 | |

**GPU time** (RTX 4060 Laptop, 8 GB; estimates, so replace them with your own first-epoch timing):

| Runs | Approx. GPU time |
|---|---:|
| C0, C1, C2 at 640 | 1–1.5 h each |
| C3 at 960 | 2–3 h |
| C0 seeds 1 and 2 | 2–3 h |
| Evaluation of everything | 2–4 h |
| **Core total** | **~9–14 h**, which is 3–4 overnight runs |
| Optional C4, X1, X2, X3 | ~1–1.5 h each |

If time runs short, keep C0, C1, C2 and C3 (seed 0) first, then add the seed repeats, and only then the optional runs.

---

## Step 0: Key ideas (read once)

- **Transfer learning / fine-tuning:** start from weights trained on COCO and continue training on UA-DETRAC. The network keeps its general visual features and adapts them to elevated, fixed CCTV viewpoints. Training from scratch on 60 videos would be far worse.
- **Learning objective** (for the report): the Ultralytics YOLOv8 detection loss is the sum of three terms.
  - a box term made of two losses: **CIoU** (overlap, centre distance and aspect ratio) and **DFL** (distribution focal loss, which sharpens box edges);
  - a **binary cross-entropy** term that learns the classes.

  Training on 4 classes replaces COCO's 80-class output layer with a new 4-class one. Every other weight is copied from COCO.
- **Augmentation:** random changes to training images, so the model sees more variety than the raw frames contain. It is applied during training only, never at test time.
  - Ultralytics' **default policy** is mosaic (4 images in one), scale ±50%, translation ±10%, horizontal flip 50%, and HSV colour jitter. Mosaic is switched off for the last 10 epochs.
  - **CCTV-tailored** augmentation (C2) adds the conditions that UA-DETRAC actually contains: dusk and night, rain, motion blur, compression and occlusion.
  - Vertical flips and rotations are **not** used. The cameras are fixed, so vehicles are never upside down or tilted.
- **Letterbox resizing (`imgsz`):** the 960×540 frame is scaled so that its long side becomes `imgsz`, and the rest is padded with grey. At 640, a 20-pixel car shrinks to 13 pixels. At 960, nothing shrinks.
- **CLAHE (Contrast Limited Adaptive Histogram Equalisation):** a local contrast filter on the brightness channel. It brightens dark regions without blowing out the light ones. Because it is *preprocessing*, not augmentation, it must be applied to the training frames **and** to every test frame.
- **Seeds:** GPU training is not exactly repeatable. Training C0 three times shows how much a result moves just from randomness.
- **Optimizer:** Ultralytics' default `optimizer="auto"` **ignores `lr0`**. It picks AdamW for runs of up to 10,000 iterations and MuSGD for longer ones; this was checked in `engine/trainer.py` of Ultralytics 8.4.174. A 50-epoch run at batch 32 is about 11,700 iterations, right at that border, so this guide always sets `optimizer="SGD"` and `lr0=0.01`.
- **Catastrophic forgetting** (Ultralytics issue #10038, the professor's reference): a model fine-tuned on one domain gets worse at what it knew before.
  - The fixes suggested in that thread are fewer epochs, a lower learning rate, freezing the backbone, and mixing in the original data.
  - Here the COCO classes disappear by design, because the new head has 4 classes. What *can* be measured is how well the fine-tuned model still finds vehicles in ordinary COCO photos. That is the optional check in Step 6.8.

---

## Step 1: Prerequisites and folder layout

From the zero-shot baseline you need:
- `data/ua-detrac/` (with `DETRAC-Images`, `DETRAC-Train-Annotations-XML` and `DETRAC-Test-Annotations-XML`)
- `work/detrac_yolo_eval/samples.csv`, the test frame list (image, label, weather; every 10th frame of the 40 test videos), made by `prepare_test_set.ipynb`

`yolov8n.pt` and `yolo11n.pt` download automatically.

New folders:

```text
work/detrac_train_yolo/          training data in YOLO format (images/{train,val}, labels/{train,val}, data.yaml, split.json)
work/detrac_train_yolo_clahe/    CLAHE copy of the same data (only if C4 runs)
runs/finetune/<experiment>/      Ultralytics training runs (weights, results.csv, train_batch*.jpg, args.yaml)
results/finetune/                evaluation CSVs and figures for the report
results/task3/                   Task 3 figures
data/coco/                       COCO val2017, only for the optional forgetting check (~1 GB)
```

Create the notebook `finetune_yolo_uadetrac.ipynb` in the project folder and run the code blocks of Steps 2–8 in order, one cell each. Task 3 has its own notebook (Step 10).

**The golden rule:** the 40 test videos are used **only** for the final evaluation. Every decision is made on 6 validation videos carved out of the 60 *training* videos. That covers early stopping, the best epoch, which configuration is "best", and which model goes into the figures and the demo. Never choose anything by its test score.

---

## Step 2: Installation and environment check

`albumentations` is needed for the CCTV augmentation (C2). Ultralytics uses it through its `augmentations=` training argument.

```python
%pip install -q ultralytics torchmetrics pycocotools albumentations pandas matplotlib
```

```python
import os, sys, re, json, csv, random, shutil, platform, time, pickle, zipfile, urllib.request
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import cv2
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import ultralytics
from ultralytics import YOLO
try:
    import albumentations as A
    ALBU = A.__version__
except ImportError:
    A, ALBU = None, "not installed"

ENV = {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
       "opencv": cv2.__version__, "albumentations": ALBU,
       "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"}
print(ENV)
assert torch.cuda.is_available(), "Fine-tuning on CPU is impractically slow - install the CUDA build of torch first."
```

Expected: `GPU: NVIDIA GeForce RTX 4060 Laptop GPU`. Copy this line into the report's *Tools* section.

**Windows notes:**
- Keep the laptop **plugged in**, with the power mode set to *Best performance*.
- Close GPU-heavy apps (games, video) while training or measuring speed.
- If training crashes in the data loader (`DataLoader worker`, `BrokenPipe`, `spawn`), set `WORKERS = 0`.

### Configuration

Setting the environment variable `FT_SMOKE=1` runs a tiny version of every step into `work/finetune_smoke/`: 2 training videos, 1 epoch and about 100 test frames. Use it to check the pipeline in minutes before the real run.

```python
SMOKE = os.environ.get("FT_SMOKE") == "1"

PROJECT = Path.cwd()
DATA_ROOT = PROJECT / "data" / "ua-detrac"
WORK = PROJECT / "work"
BASE = WORK / "finetune_smoke" if SMOKE else PROJECT
TRAIN_DIR = (BASE / "train_yolo") if SMOKE else (WORK / "detrac_train_yolo")
RUNS = (BASE / "runs") if SMOKE else (PROJECT / "runs" / "finetune")
OUT = (BASE / "results") if SMOKE else (PROJECT / "results" / "finetune")
for d in (TRAIN_DIR, RUNS, OUT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = 0
SEED = 0                         # seed for the split and the main runs; C0 is repeated with seeds 1 and 2
FRAME_STEP = 10                  # every 10th frame (0.4 s apart at 25 fps); same sampling as the test set
EPOCHS = 1 if SMOKE else 50
PATIENCE = 15                    # early stopping on the validation videos
OPTIMIZER = "SGD"                # explicit: optimizer="auto" would silently ignore lr0
LR0 = 0.01
BATCH = {640: 32, 960: 16}       # fits 8 GB VRAM; halve on "CUDA out of memory"
WORKERS = 4                      # set to 0 if the data loader crashes on Windows
CONF = 0.001                     # evaluation confidence threshold (same as the baseline)
LABEL_CONF = 0.25                # confidence for label accuracy / confusion matrices (same as the baseline)
RUN_OPTIONAL = False             # True -> also train C4 (CLAHE), X1 (YOLO11n), X2 (single class), X3 (frozen backbone)
RUN_FORGETTING = False           # True -> COCO val2017 vehicle check (Step 6.8; downloads ~1 GB once)

DETRAC_NAMES = ["car", "bus", "van", "others"]       # ids match the test labels made by the baseline notebook
CLASS_ID = {n: i for i, n in enumerate(DETRAC_NAMES)}
WEATHER = ["sunny", "cloudy", "rainy", "night"]
print("SMOKE:", SMOKE, "| train data:", TRAIN_DIR, "| runs:", RUNS, "| results:", OUT)
```

---

## Step 3 (Task 1): Understand the dataset and split it without leakage

### 3.1 Locate the data

UA-DETRAC has 100 videos, all 960×540 at 25 fps, from 24 locations in Beijing and Tianjin.
- **Training:** 60 videos (83,791 frames).
- **Test:** 40 videos (56,340 frames).

Annotation format: one XML file per video, which holds:
- the video's weather (`sence_weather`) and camera state (`camera_state`: stable or unstable);
- **ignored regions**: areas where vehicles were not labelled;
- for every frame, the vehicles, each with:
  - a box (`left`, `top`, `width`, `height` in pixels)
  - `vehicle_type` (car, bus, van, others)
  - `truncation_ratio`
  - `orientation`
  - `speed`
  - an optional occlusion block

```python
def find_xmls(folder):
    return sorted(p for p in (DATA_ROOT / folder).rglob("*") if p.suffix.lower() == ".xml")

def read_sequence(xml_path):
    root = ET.parse(xml_path).getroot()
    attr = root.find("sequence_attribute")
    ign = root.find("ignored_region")
    return {"name": root.get("name"), "xml": xml_path, "root": root,
            "weather": attr.get("sence_weather", "unknown") if attr is not None else "unknown",
            "camera": attr.get("camera_state", "unknown") if attr is not None else "unknown",
            "ignored": [] if ign is None else [[float(b.get(k)) for k in ("left", "top", "width", "height")]
                                               for b in ign.findall("box")]}

def site_of(name):
    # MVI_40211, MVI_40212, MVI_40213 -> site 4021: clips that differ only in the last digit come from one camera site
    return int(name[4:]) // 10

train_xmls, test_xmls = find_xmls("DETRAC-Train-Annotations-XML"), find_xmls("DETRAC-Test-Annotations-XML")
first = ET.parse(train_xmls[0]).getroot().get("name")
IMG_ROOT = next(p for p in (DATA_ROOT / "DETRAC-Images").rglob(first) if p.is_dir()).parent

TRAIN_SEQS = {}
for x in train_xmls:
    s = read_sequence(x)
    types = {a.get("vehicle_type") for a in s["root"].iter("attribute")}
    TRAIN_SEQS[s["name"]] = {"xml": x, "weather": s["weather"], "camera": s["camera"], "site": site_of(s["name"]),
                             "has_bus": "bus" in types, "has_others": "others" in types}
TEST_NAMES = {ET.parse(x).getroot().get("name") for x in test_xmls}

assert not set(TRAIN_SEQS) & TEST_NAMES, "train/test overlap!"
assert not {site_of(n) for n in TRAIN_SEQS} & {site_of(n) for n in TEST_NAMES}, "a camera site is in both train and test"
print(len(TRAIN_SEQS), "training videos:", dict(Counter(v["weather"] for v in TRAIN_SEQS.values())),
      "|", len({v["site"] for v in TRAIN_SEQS.values()}), "camera sites")
print(len(TEST_NAMES), "test videos (never used for training) | images in", IMG_ROOT)
```

Expected:
- `60 training videos: {'sunny': 15, 'cloudy': 19, 'rainy': 10, 'night': 16} | 35 camera sites`
- 40 test videos, with no overlap of videos or sites.

### 3.2 Dataset statistics (for the report's dataset section)

These are counted on every 10th frame (the frames that are actually used), per video, for the training and test videos.

```python
def video_stats(xml_path, subset):
    s = read_sequence(xml_path)
    boxes, tracks = Counter(), {n: set() for n in DETRAC_NAMES}
    st = Counter()
    for fr in s["root"].findall("frame"):
        if (int(fr.get("num")) - 1) % FRAME_STEP:
            continue
        st["frames"] += 1
        for t in fr.iter("target"):
            a, b = t.find("attribute"), t.find("box")
            v = a.get("vehicle_type") if a is not None and a.get("vehicle_type") in CLASS_ID else "others"
            boxes[v] += 1; tracks[v].add(t.get("id"))
            st["small (<=32x32 px)"] += float(b.get("width")) * float(b.get("height")) <= 32 ** 2
            st["occluded"] += t.find("occlusion") is not None
            st["truncated"] += a is not None and float(a.get("truncation_ratio", 0)) > 0
    return {"video": s["name"], "subset": subset, "weather": s["weather"], "camera": s["camera"],
            "ignored regions": len(s["ignored"]), **st, "boxes": sum(boxes.values()),
            **{f"{n} boxes": boxes[n] for n in DETRAC_NAMES}, **{f"{n} vehicles": len(tracks[n]) for n in DETRAC_NAMES}}

stats = pd.DataFrame([video_stats(x, "train") for x in tqdm(train_xmls, desc="train XML")]
                     + [video_stats(x, "test") for x in tqdm(test_xmls, desc="test XML")])
stats.to_csv(OUT / "dataset_stats_by_video.csv", index=False)
num = stats.columns.drop(["video", "subset", "weather", "camera"])
by_subset = stats.groupby("subset")[num].sum()
share = by_subset[[f"{n} boxes" for n in DETRAC_NAMES]].div(by_subset["boxes"], axis=0).mul(100).round(1)
display(by_subset.T, share)
stats.groupby(["subset", "weather"])[["frames", "boxes", "small (<=32x32 px)", "others boxes"]].sum()
```

Expected for the training videos (every 10th frame, before ignored-region filtering):

| Class | Boxes | Share | Distinct vehicles |
|---|---:|---:|---:|
| car | 52,332 | 84% | ~5,170 |
| van | 5,959 | 10% | ~610 |
| bus | 3,410 | 5.5% | 106 |
| others | **385** | **0.6%** | **43** |

13.5% of the boxes are small (≤ 32×32 px). Only 27 of the 60 training videos contain any "others".

**The key fact for the report:** the model sees only **43 physical "others" vehicles**, so whatever any method achieves for that class is limited by data. Say so.

**Data-quality issues to describe in the report:**
- **Ignored regions:** they contain real, unlabelled vehicles (far away, or parked). See Step 4.
- **Class imbalance:** 84% of boxes are cars.
- **"others" is a mixed bag:** trucks, tankers, unusual vehicles.
- **Box offsets:** some boxes are slightly off the vehicle. Check this in the label-check figure.
- **Unstable cameras:** 38 of the 60 training videos are marked "unstable" (camera shake).
- **Near-duplicate frames:** neighbouring frames are almost identical (25 fps), which is why only every 10th frame is used.

### 3.3 Training / validation / test split (leakage prevention)

- **Test:** the 40 official test videos. They are untouched until Step 6, and they share no camera site with training (checked above).
- **Validation:** 6 of the 60 training videos, used for early stopping and for every model choice. The rules:
  1. **Whole videos only.** A frame-level split would put near-identical frames on both sides.
  2. **Whole camera sites only.** Clips of the same site (e.g. MVI_40211/40212/40213) stay together, so the model is never validated on a scene it trained on.
  3. **Weather in proportion:** 1 sunny, 2 cloudy, 1 rainy, 2 night, which matches the 15/19/10/16 training mix.
  4. **Enough rare classes:** at least 2 validation videos must contain "others" and at least 2 must contain buses. Otherwise the validation set cannot score them.
- The split is drawn with seed 0, saved to `split.json`, and reused by every experiment.

```python
VAL_PER_WEATHER = {"sunny": 1, "cloudy": 2, "rainy": 1, "night": 2}
MIN_VAL_WITH = {"has_others": 2, "has_bus": 2}
split_file = TRAIN_DIR / "split.json"
if split_file.exists():
    split = json.loads(split_file.read_text())
else:
    sites = {}
    for n, v in sorted(TRAIN_SEQS.items()):
        sites.setdefault(v["site"], []).append(n)
    assert all(len({TRAIN_SEQS[n]["weather"] for n in ns}) == 1 for ns in sites.values()), "a site mixes weathers"
    rng = random.Random(SEED)
    for attempt in range(10_000):
        val = []
        for w, k in VAL_PER_WEATHER.items():
            cands = [s for s, ns in sites.items() if TRAIN_SEQS[ns[0]]["weather"] == w]
            rng.shuffle(cands); picked = []
            for s in cands:                                   # whole sites, until the weather quota is met
                if len(picked) + len(sites[s]) <= k:
                    picked += sites[s]
            val += picked[:k] if len(picked) >= k else []
        if (len(val) == sum(VAL_PER_WEATHER.values())
                and all(sum(TRAIN_SEQS[n][f] for n in val) >= m for f, m in MIN_VAL_WITH.items())):
            break
    else:
        raise RuntimeError("no split satisfies the constraints")
    train = sorted(set(TRAIN_SEQS) - set(val))
    assert not {site_of(n) for n in train} & {site_of(n) for n in val}, "a site is in train and val"
    if SMOKE:
        train, val = train[:2], val[:1]
    split = {"seed": SEED, "attempts": attempt + 1, "train": train, "val": sorted(val)}
    split_file.write_text(json.dumps(split, indent=1))
print("train videos:", len(split["train"]), "| val videos:", len(split["val"]))
pd.DataFrame([{"video": n, **{k: TRAIN_SEQS[n][k] for k in ("weather", "camera", "site", "has_bus", "has_others")}}
              for n in split["val"]])
```

**Visual check of the split.** Each validation video is shown next to the training video with the nearest ID. They must show **different scenes**. If two look like the same camera view, move that site to validation as well: edit `split.json` by hand and note it in the report.

```python
def show_split_check():
    val, train = split["val"], split["train"]
    fig, axes = plt.subplots(len(val), 2, figsize=(10, 2.9 * len(val)), squeeze=False)
    for row, v in zip(axes, val):
        near = min(train, key=lambda t: abs(int(t[4:]) - int(v[4:])))
        for ax, n, tag in zip(row, (v, near), ("VAL", "nearest TRAIN")):
            img = cv2.imread(str(IMG_ROOT / n / "img00001.jpg"))
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{tag}: {n} ({TRAIN_SEQS[n]['weather']})", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "split_check.png", dpi=90); plt.show()

show_split_check()
```

---

## Step 4 (Task 1): Data processing pipeline, preprocessing and representation

### 4.1 The pipeline

| # | Step | What it does | Why |
|---|---|---|---|
| 1 | Load | parse the XML; read the JPEG frame (OpenCV, BGR) | the annotation format is per video, not per image |
| 2 | Sample | keep every 10th frame | near-duplicate neighbours add cost, not information; matches the test sampling |
| 3 | Clean: ignored regions | paint ignored regions black, and drop ground truth with > 50% of its area inside them | vehicles in those regions are unlabelled; unmasked, they would teach the model that real vehicles are background |
| 4 | Clean: boxes | clip boxes to the frame; drop boxes ≤ 1 px wide or high | invalid boxes break the loss |
| 5 | Convert labels | to YOLO txt: `class cx cy w h`, normalised 0–1, classes car 0, bus 1, van 2, others 3 | the format Ultralytics reads; ids match the test labels |
| 6 | Resize | letterbox to `imgsz` (640 or 960), aspect ratio kept, grey (114) padding | a fixed-size square input for batching; the size sets how many pixels a distant car keeps |
| 7 | Normalise and batch | RGB, divide by 255, a tensor of shape (batch, 3, imgsz, imgsz) | the network's input format |
| 8 | Augment (training only) | the configuration's augmentation policy (C0, C1 or C2) | more variety; never applied at test time |
| 9 | Enhance (C4 only) | CLAHE on the L channel (LAB colour space), on training **and** test frames | tests whether contrast enhancement helps dark frames |

Steps 1–5 run once below and write the YOLO dataset. Steps 6–8 happen inside Ultralytics during training. Step 9 is a separate CLAHE copy of the dataset (Step 4.3).

The **test** frames go through steps 1, 6 and 7 only: they stay raw, and the ignored regions are filtered *after* inference, exactly as in the baseline protocol.

### 4.2 Convert the training videos to YOLO format

```python
def ignored_mask(boxes, h, w):
    m = np.zeros((h, w), np.uint8)
    for l, t, bw, bh in boxes:
        m[max(int(np.floor(t)), 0):int(np.ceil(t + bh)), max(int(np.floor(l)), 0):int(np.ceil(l + bw))] = 1
    return m

def ioa_in_mask(xyxy, ii):
    # fraction of each box inside the mask, via the integral image ii
    b = np.asarray(xyxy, np.float64).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros(0)
    H, W = ii.shape[0] - 1, ii.shape[1] - 1
    x1 = np.clip(np.floor(b[:, 0]), 0, W).astype(int); y1 = np.clip(np.floor(b[:, 1]), 0, H).astype(int)
    x2 = np.clip(np.ceil(b[:, 2]), 0, W).astype(int);  y2 = np.clip(np.ceil(b[:, 3]), 0, H).astype(int)
    inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    return np.clip(inside / np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9), 0, 1)

def convert_train_sequence(name, subset):
    s = read_sequence(TRAIN_SEQS[name]["xml"])
    img_dir, lbl_dir = TRAIN_DIR / "images" / subset, TRAIN_DIR / "labels" / subset
    img_dir.mkdir(parents=True, exist_ok=True); lbl_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    mask = ii = None
    for frame in s["root"].findall("frame"):
        num = int(frame.get("num"))
        if (num - 1) % FRAME_STEP:                                   # 2) sample
            continue
        src = IMG_ROOT / name / f"img{num:05d}.jpg"
        img = cv2.imread(str(src)) if src.exists() else None          # 1) load
        if img is None:
            continue
        h, w = img.shape[:2]
        if mask is None:
            mask = ignored_mask(s["ignored"], h, w)
            ii = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        img[mask.astype(bool)] = 0                                   # 3) paint ignored regions black

        boxes, cls = [], []
        tl = frame.find("target_list")
        for tgt in ([] if tl is None else tl.findall("target")):
            b = tgt.find("box")
            l, t, bw, bh = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            a = tgt.find("attribute")
            boxes.append([l, t, l + bw, t + bh])
            cls.append(CLASS_ID.get(a.get("vehicle_type") if a is not None else "others", CLASS_ID["others"]))
        boxes, cls = np.array(boxes).reshape(-1, 4), np.array(cls, dtype=int)
        keep = ioa_in_mask(boxes, ii) <= 0.5                         # 3) drop GT inside ignored regions
        stats["dropped (ignored region)"] += int((~keep).sum())
        boxes, cls = boxes[keep], cls[keep]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w); boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        ok = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)   # 4) clip and drop invalid
        stats["dropped (invalid)"] += int((~ok).sum())
        boxes, cls = boxes[ok], cls[ok]

        stem = f"{name}_{num:05d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
        lines = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for (x1, y1, x2, y2), c in zip(boxes, cls)]          # 5) YOLO format, class ids 0-3
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        stats.update(frames=1, boxes=len(boxes), small=int((areas <= 32**2).sum()))
        stats.update(DETRAC_NAMES[c] for c in cls)
    return stats

done_file = TRAIN_DIR / "converted.json"
if done_file.exists():
    conv = json.loads(done_file.read_text())
    assert conv.get("classes") == DETRAC_NAMES, f"{TRAIN_DIR} was converted with other classes; delete it and rerun"
    print("Already converted:", conv)
else:
    conv = {"classes": DETRAC_NAMES}
    for subset in ("train", "val"):
        tot = Counter()
        for name in tqdm(split[subset], desc=f"convert {subset}"):
            tot += convert_train_sequence(name, subset)
        conv[subset] = dict(tot)
    done_file.write_text(json.dumps(conv, indent=1))
    print(conv)

def write_yaml(root):
    y = root / "data.yaml"
    y.write_text(f'path: "{root.as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n'
                 + "".join(f"  {i}: {n}\n" for i, n in enumerate(DETRAC_NAMES)))
    return y

DATA_YAMLS = {"raw": write_yaml(TRAIN_DIR)}
print(DATA_YAMLS["raw"].read_text())
```

Expected for the full run: about 8,400 frames (roughly 7,600 training and 800 validation, depending on the split), and about 60,000 boxes after a few thousand are dropped inside ignored regions. It takes 5–10 minutes and about 1.5 GB of disk. Report the per-class counts of the *training* subset.

**Check the labels visually** before spending GPU hours:

```python
def show_train_samples(subset="train", n=4, seed=0):
    imgs = sorted((TRAIN_DIR / "images" / subset).glob("*.jpg"))
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 3.4))
    for ax, p in zip(axes, random.Random(seed).sample(imgs, min(n, len(imgs)))):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); h, w = img.shape[:2]
        for line in (TRAIN_DIR / "labels" / subset / f"{p.stem}.txt").read_text().splitlines():
            c, cx, cy, bw, bh = map(float, line.split())
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            small = (x2 - x1) * (y2 - y1) <= 32**2
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255) if small else (0, 255, 0), 2)
            cv2.putText(img, DETRAC_NAMES[int(c)], (int(x1), max(int(y1) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        ax.imshow(img); ax.set_title(p.stem, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / f"train_label_check_{subset}.png", dpi=100); plt.show()

show_train_samples("train")
show_train_samples("val")
```

How to read the figure:
- Green boxes are vehicles and magenta boxes are small vehicles; the yellow text is the class.
- Black rectangles are the masked ignored regions.
- Boxes must sit tightly on vehicles, none should appear inside black areas, and the class names should match what you see.

### 4.3 Preprocessing and augmentation configurations

Three things are defined here:
- the **augmentation policies** of C0 (default), C1 (none) and C2 (CCTV);
- the **CLAHE** enhancement used by C4;
- a preview figure.

**Hidden defaults, made explicit.** When `albumentations` is installed, Ultralytics quietly adds its own set of transforms at probability 1% each: blur, median blur, grayscale and CLAHE. Every configuration here passes its augmentation list explicitly: an empty list for C0 and C1, the CCTV list for C2. That keeps C0 identical to Ultralytics' built-in policy and makes the comparison clean.

```python
AUG_DEFAULT = dict(augmentations=[])          # Ultralytics' built-in policy: mosaic 1.0, scale 0.5, translate 0.1,
                                              # fliplr 0.5, HSV (h 0.015, s 0.7, v 0.4); no extra Albumentations
AUG_NONE = dict(mosaic=0.0, scale=0.0, translate=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, augmentations=[])

def aug_cctv():
    # Default policy + transforms that mimic UA-DETRAC's hard conditions. Applied after mosaic, per training image.
    assert A is not None, "C2 needs albumentations: run the %pip cell in Step 2 and restart the kernel"
    return dict(hsv_v=0.5, augmentations=[
        A.RandomBrightnessContrast(brightness_limit=(-0.35, 0.1), contrast_limit=(-0.3, 0.1), p=0.4),  # dusk / night / overcast
        A.RandomRain(p=0.1),                                                                       # rain streaks
        A.OneOf([A.MotionBlur(blur_limit=(3, 7)), A.GaussianBlur(blur_limit=(3, 5))], p=0.2),      # motion, defocus, wet lens
        A.ImageCompression(quality_range=(40, 90), p=0.2),                                         # CCTV compression artefacts
        A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(0.02, 0.08),
                        hole_width_range=(0.02, 0.08), fill=114, p=0.3),                           # occlusion (random erasing)
    ])

AUG = {"default": lambda: AUG_DEFAULT, "none": lambda: AUG_NONE, "cctv": aug_cctv}

def clahe_bgr(img, clip=2.0, tiles=8):
    # CLAHE on the lightness channel only, so colours are not distorted
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

PRE = {"raw": None, "clahe": clahe_bgr}      # preprocessing applied to every input frame of a model (train AND test)
```

**Preview figure** (for the report). It shows one night training frame and one daytime frame going through the pipeline: raw, then masked, then letterboxed at 640 and 960, then CLAHE, then each CCTV transform. For the letterbox panels, the smallest labelled vehicle in the frame is cropped and enlarged, so you can see how many pixels it keeps at each size.

```python
from ultralytics.data.augment import LetterBox

def preview_processing():
    night = next(n for n in sorted(TRAIN_SEQS) if TRAIN_SEQS[n]["weather"] == "night")    # illustration only
    day = split["train"][0]
    rows = []
    for name in (day, night):
        s = read_sequence(TRAIN_SEQS[name]["xml"])
        raw = cv2.imread(str(IMG_ROOT / name / "img00001.jpg")); h, w = raw.shape[:2]
        mask = ignored_mask(s["ignored"], h, w)
        masked = raw.copy(); masked[mask.astype(bool)] = 0
        panels = [("raw", raw), ("ignored regions masked", masked)]
        # the smallest labelled vehicle outside the ignored regions, to show what resizing does to it
        fr = next(f for f in s["root"].findall("frame") if f.get("num") == "1")
        bx = np.array([[float(b.get(k)) for k in ("left", "top", "width", "height")] for b in fr.iter("box")]).reshape(-1, 4)
        bx = bx[ioa_in_mask(np.c_[bx[:, :2], bx[:, :2] + bx[:, 2:]], np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))) <= 0.5]
        l, t, bw, bh = bx[np.argmin(bx[:, 2] * bx[:, 3])]
        for z in (640, 960):                      # letterbox, then crop 120x68 original px around that vehicle, enlarged
            lb = LetterBox((z, z))(image=masked); sc = z / w; top = (z - h * sc) / 2
            cx, cy = (l + bw / 2) * sc, top + (t + bh / 2) * sc
            x0, y0 = int(max(cx - 60 * sc, 0)), int(max(cy - 34 * sc, 0))
            crop = lb[y0:y0 + int(68 * sc), x0:x0 + int(120 * sc)]
            panels.append((f"letterbox {z}: vehicle is {bw * sc:.0f}x{bh * sc:.0f} px",
                           cv2.resize(crop, (240, 136), interpolation=cv2.INTER_NEAREST)))
        panels.append(("CLAHE (C4)", clahe_bgr(masked)))
        if A is not None:
            for t in aug_cctv()["augmentations"]:
                t.p = 1.0
                if isinstance(t, A.OneOf):
                    t.transforms[0].p = 1.0
                aug = t(image=masked)["image"]
                change = np.abs(aug.astype(np.int16) - masked.astype(np.int16)).max(-1).astype(np.float32)
                if change.mean() < 6:     # subtle at thumbnail size: show a zoomed before|after crop where it changed most
                    cy, cx = np.unravel_index(cv2.boxFilter(change, -1, (121, 121)).argmax(), change.shape)
                    y0 = int(np.clip(cy - 68, 0, aug.shape[0] - 136)); x0 = int(np.clip(cx - 120, 0, aug.shape[1] - 240))
                    pair = np.hstack([masked[y0:y0 + 136, x0:x0 + 240], np.full((136, 4, 3), 255, np.uint8),
                                      aug[y0:y0 + 136, x0:x0 + 240]])
                    panels.append((f"C2: {type(t).__name__} (zoom: before | after)", pair))
                else:
                    panels.append((f"C2: {type(t).__name__}", aug))
        rows.append((name, panels))
    ncol = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.2 * ncol, 2.2 * len(rows)), squeeze=False)
    for axr, (name, panels) in zip(axes, rows):
        for ax in axr:
            ax.axis("off")
        for ax, (title, im) in zip(axr, panels):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(f"{name}: {title}", fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "processing_preview.png", dpi=110); plt.show()

preview_processing()
```

The real augmented training batches, mosaic included, are saved by Ultralytics as `runs/finetune/<run>/train_batch*.jpg`. Step 5.3 puts them side by side for C0, C1 and C2.

**CLAHE copy of the dataset** (only if C4 runs). Preprocessing has to happen *before* Ultralytics reads the images, so C4 trains on a CLAHE copy of the converted frames. Test frames get the same CLAHE at prediction time (Step 6).

```python
def make_clahe_copy():
    root = TRAIN_DIR.with_name(TRAIN_DIR.name + "_clahe")
    if not (root / "DONE").exists():
        for sub in ("train", "val"):
            (root / "images" / sub).mkdir(parents=True, exist_ok=True)
            for p in tqdm(sorted((TRAIN_DIR / "images" / sub).glob("*.jpg")), desc=f"CLAHE {sub}"):
                cv2.imwrite(str(root / "images" / sub / p.name), clahe_bgr(cv2.imread(str(p))))
            shutil.copytree(TRAIN_DIR / "labels" / sub, root / "labels" / sub, dirs_exist_ok=True)
        (root / "DONE").write_text("ok")
    return write_yaml(root)
```

### 4.4 Image representation

The brief asks how images are *represented* for learning. Three representations are relevant, and the report should contrast them:
- **Raw pixels:** the network's input is a normalised RGB tensor (3 × 640 × 640 after letterboxing). No hand-designed features are computed.
- **Handcrafted features:** gradients, edges, Harris corners, ORB/SIFT descriptors. They are computed in Task 3A on the same CCTV frames. They describe local structure, but they are not learned and do not know what a vehicle is.
- **Deep features (LO3):** YOLOv8n's convolutional backbone turns the pixels into feature maps. Early layers respond to edges and textures, and deeper layers respond to vehicle parts and whole vehicles at strides 8, 16 and 32. The detection head reads those maps. Fine-tuning changes *this* representation, which is why it can improve both boxes and labels.

The cell below shows what the network computes from one test frame, using zero-shot YOLOv8n:
- the **feature maps** of a few layers (the mean absolute activation over all channels). Forward hooks capture them during one forward pass.
  - Layers 2, 4 and 6 are backbone stages at strides 4, 8 and 16.
  - Layer 9 (SPPF) is the deepest backbone output, at stride 32.
  - Layer 15 is the stride-8 neck output that the head uses for small objects.
- Ultralytics' **LayerCAM heatmap** (`visualize=True`), which shows which image regions the detections are based on.

After training, Step 7 reruns this cell with BEST's `best.pt` so you can compare the two.

For the *shape* of this deep representation, use `results/finetune/backbone_volumes_yolov8n.png` (made in Step 5.1). It shows the 3 × 640 × 640 pixel tensor becoming 256 × 20 × 20 feature maps. Put it next to the feature-map figure below: the volume figure gives the sizes, and the feature maps show what those channels respond to.

```python
def feature_maps(weights, tag, layers=(2, 4, 6, 9, 15)):
    with open(WORK / "detrac_yolo_eval" / "samples.csv", newline="") as f:
        _, lbl, _ = next(csv.reader(f))
    seq, num = Path(lbl).stem.rsplit("_", 1); frame = IMG_ROOT / seq / f"img{int(num):05d}.jpg"
    img = cv2.imread(str(frame)); yolo = YOLO(str(weights)); net = yolo.model.eval()
    lb = LetterBox((640, 640))(image=img)
    x = torch.from_numpy(np.ascontiguousarray(lb[..., ::-1])).permute(2, 0, 1)[None].float() / 255   # BGR->RGB, 0-1
    feats = {}
    hooks = [net.model[i].register_forward_hook(lambda m, inp, out, i=i: feats.__setitem__(i, out.detach())) for i in layers]
    with torch.no_grad():
        net(x.to(next(net.parameters()).device))
    for h in hooks:
        h.remove()
    cam_dir = OUT / f"cam_{tag}"; shutil.rmtree(cam_dir, ignore_errors=True)
    yolo.predict(str(frame), imgsz=640, visualize=True, project=str(OUT), name=f"cam_{tag}", exist_ok=True,
                 device=DEVICE, verbose=False, classes=VEHICLE_COCO_IDS if str(weights).endswith("yolov8n.pt") else None)
    cam = next(cam_dir.glob("*_cam.jpg"), None)
    panels = [("input (letterboxed 640)", cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))]
    panels += [(f"layer {i} {type(net.model[i]).__name__} {tuple(feats[i].shape[1:])}", feats[i][0].abs().mean(0).cpu().numpy()) for i in layers]
    if cam is not None:
        panels.append(("LayerCAM: evidence for detections", cv2.cvtColor(cv2.imread(str(cam)), cv2.COLOR_BGR2RGB)))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.4))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im, cmap=None if im.ndim == 3 else "viridis"); ax.set_title(t, fontsize=7); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / f"feature_maps_{tag}.png", dpi=110); plt.show()

VEHICLE_COCO_IDS = [2, 3, 5, 7]
feature_maps("yolov8n.pt", "zeroshot")
```

---

## Step 5 (Task 2): Model, training settings and the experiment matrix

### 5.1 Model choice (justify this in the report)

**The choice: YOLOv8n as the main model; YOLO11n as the zero-shot reference and an optional replication (X1).** Both start from COCO-pretrained weights (transfer learning).

YOLOv8n is a one-stage, anchor-free detector with three parts:
- a CSP backbone;
- a PAN feature-pyramid neck;
- a decoupled head that predicts at strides 8, 16 and 32.

YOLO11n has the same overall layout, but its blocks are lighter (C3k2) and it adds a spatial-attention block (C2PSA).

#### Architecture and layer structure (for the report's model figure)

**The building blocks** (cite [1]–[5] for the models and [6]–[11] for the components):

| Block | What it does | Origin |
|---|---|---|
| `Conv` | Conv2d + BatchNorm + SiLU activation. With stride 2 it halves the resolution. | standard |
| `C2f` (v8) | A CSP block: splits the channels, sends one part through *n* bottlenecks, and concatenates every intermediate output. This gives rich gradient flow at low cost. | CSPNet [6] |
| `C3k2` (11) | A C2f-style block whose inner bottlenecks can be small C3k blocks. It has fewer parameters for the same width. | [4], [6] |
| `SPPF` | Spatial pyramid pooling, fast: three chained 5×5 max-pools whose outputs are concatenated. It widens the receptive field at stride 32. | SPP [8] |
| `C2PSA` (11 only) | Position-sensitive attention on the stride-32 map: self-attention over spatial positions, helpful for crowded scenes. | [4] |
| `Upsample` + `Concat` | The top-down path of the neck. Deep, semantic features are upsampled and joined with shallower, sharper backbone features (FPN idea). | FPN/PANet [7] |
| `Conv` (stride 2) + `Concat` | The bottom-up path of the neck. It sends localisation detail back up to the deep levels. | PANet [7] |
| `Detect` | A decoupled, anchor-free head at strides 8, 16 and 32. The box branch predicts each side's distance as a distribution (DFL, 16 bins); the class branch gives one sigmoid score per class. During training, targets are assigned by the Task-Aligned Assigner. | [9], [10], [11] |

**Layer by layer** (read from the real models at 640×640 with the cell below, so these numbers are checked, not copied):

| # | YOLOv8n block | Output (C×H×W) | Params | YOLO11n block | Output (C×H×W) | Params |
|---:|---|---|---:|---|---|---:|
| 0 | Conv | 16×320×320 | 464 | Conv | 16×320×320 | 464 |
| 1 | Conv | 32×160×160 | 4,672 | Conv | 32×160×160 | 4,672 |
| 2 | C2f ×1 | 32×160×160 | 7,360 | C3k2 | 64×160×160 | 6,640 |
| 3 | Conv | 64×80×80 | 18,560 | Conv | 64×80×80 | 36,992 |
| 4 | C2f ×2 | 64×80×80 (P3) | 49,664 | C3k2 | 128×80×80 (P3) | 26,080 |
| 5 | Conv | 128×40×40 | 73,984 | Conv | 128×40×40 | 147,712 |
| 6 | C2f ×2 | 128×40×40 (P4) | 197,632 | C3k2 | 128×40×40 (P4) | 87,040 |
| 7 | Conv | 256×20×20 | 295,424 | Conv | 256×20×20 | 295,424 |
| 8 | C2f ×1 | 256×20×20 | 460,288 | C3k2 | 256×20×20 | 346,112 |
| 9 | SPPF | 256×20×20 (P5) | 164,608 | SPPF | 256×20×20 | 164,608 |
| 10 | Upsample | 256×40×40 | 0 | **C2PSA** | 256×20×20 (P5) | 249,728 |
| 11–15 / 11–16 | neck, top-down (Upsample, Concat, C2f/C3k2) | ends at 64×80×80 | 185,472 | same | ends at 64×80×80 | 143,392 |
| 16–21 / 17–22 | neck, bottom-up (Conv, Concat, C2f/C3k2) | ends at 256×20×20 | 801,408 | same | ends at 256×20×20 | 650,304 |
| 22 / 23 | Detect (80 COCO classes) | boxes + classes at P3, P4, P5 | 897,664 | Detect | same | 464,912 |
| | **Total** | 23 blocks (129 layers) | **3,157,200** | | 24 blocks (181 layers) | **2,624,080** |

How to read it:
- **The "n" (nano) scale** is the same yaml as the bigger models, shrunk:
  - YOLOv8n: depth ×0.33 (3 C2f repeats become 1) and width ×0.25 (1024 channels become 256);
  - YOLO11n: depth ×0.50 and width ×0.25.
- **Where the parameters went.** YOLO11n saves about 0.5 M parameters:
  - the C3k2 blocks are cheaper than C2f;
  - its Detect head uses depthwise convolutions in the class branch (465 k vs 898 k parameters);
  - it spends part of the saving on C2PSA attention.
- **After fine-tuning on the 4 UA-DETRAC classes** only the class outputs of `Detect` shrink (80 → 4), so the total drops a little. Run the cell on your `best.pt` to report the exact number for the fine-tuned model.
- **Small vehicles live on P3** (stride 8, an 80×80 grid at 640 px). A 13 px car covers fewer than 2 grid cells, which links the architecture to H3: 960 px input makes each vehicle span more cells.

```python
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def model_structure(weights, name, imgsz=640):
    """Layer table + block diagram of a YOLO detector, read from the real model (not typed by hand)."""
    yolo = YOLO(weights)
    net = yolo.model.float().eval().cpu()
    shapes = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, k=k: shapes.__setitem__(k, tuple(o.shape[1:]) if torch.is_tensor(o) else None))
             for k, m in enumerate(net.model)]
    with torch.no_grad():
        net(torch.zeros(1, 3, imgsz, imgsz))
    for h in hooks:
        h.remove()

    cfg = net.yaml
    depth = (cfg["scales"][cfg["scale"]][0] if "scales" in cfg  # e.g. 0.33 for v8n: "3 x C2f" in the yaml becomes 1
             else cfg.get("depth_multiple", 1.0))              # (the old yolov8n.pt stores depth_multiple instead)
    layers_cfg = cfg["backbone"] + cfg["head"]
    n_backbone = len(cfg["backbone"])
    first_down = next(k for k in range(n_backbone, len(net.model))      # the first stride-2 Conv after the backbone
                      if net.model[k].type.endswith("Conv"))            # starts the bottom-up path of the neck
    rows = []
    for k, m in enumerate(net.model):
        kind = m.type.split(".")[-1]
        n_yaml = layers_cfg[k][1]
        s = shapes[k]
        rows.append(dict(
            layer=k,
            part="backbone" if k < n_backbone else "head" if kind == "Detect"
                 else "neck (top-down)" if k < first_down else "neck (bottom-up)",
            module=kind,
            inputs=str(m.f),
            repeats=max(round(n_yaml * depth), 1) if n_yaml > 1 else n_yaml,
            output=" x ".join(map(str, s)) if s else "P3, P4, P5 boxes + classes",
            stride=imgsz // s[-1] if s else None,
            params=sum(p.numel() for p in m.parameters())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"structure_{name}.csv", index=False)
    print(f"{name}: {len(df)} blocks, {df.params.sum():,} parameters "
          f"(Detect layer sized for {net.yaml.get('nc', '?')} classes)")
    print(df.drop(columns="stride").to_string(index=False))

    # Block diagram: columns = part of the network, rows = feature-map stride (resolution).
    cols = {"backbone": 0, "neck (top-down)": 1, "neck (bottom-up)": 2, "head": 3}
    strides = [2, 4, 8, 16, 32]
    groups = {}
    for r in rows:
        groups.setdefault((r["part"], r["stride"] or 0), []).append(r)
    W, ROW = 3.1, 1.6
    pos = {}
    fig, ax = plt.subplots(figsize=(16, 9))
    colours = {"backbone": "#cfe2f3", "neck (top-down)": "#d9ead3", "neck (bottom-up)": "#fff2cc", "head": "#f4cccc"}
    for (part, stride), items in groups.items():
        x = cols[part] * (W + 0.9)
        y = -(strides.index(stride) * ROW if stride else 3 * ROW)       # Detect is centred on the P4 row
        def label(r):
            mod = r["module"] + (f" x{r['repeats']}" if r["repeats"] > 1 else "")
            return f"{r['layer']:>2} {mod:<10}{r['output'].replace(' x ', 'x')}"
        lines = [label(r) for r in items]
        if part == "head":
            lines = [f"{items[0]['layer']} Detect (decoupled head)", "box branch: DFL bins -> 4 sides",
                     "class branch: BCE per class", "outputs at strides 8, 16, 32"]
        h = 2 * ROW + 0.6 if part == "head" else 0.24 * len(lines) + 0.2   # Detect spans the P3-P5 rows
        ax.add_patch(FancyBboxPatch((x, y - h / 2), W, h, boxstyle="round,pad=0.05",
                                    fc=colours[part], ec="black", lw=1))
        ax.text(x + 0.1, y, "\n".join(lines), va="center", ha="left", family="monospace", fontsize=8.5)
        for r in items:
            pos[r["layer"]] = (x, y, h)
    for k, m in enumerate(net.model):                                    # arrows between different boxes
        for src in ([m.f] if isinstance(m.f, int) else m.f):
            src = k - 1 if src == -1 else src
            if src < 0 or pos[src][:2] == pos[k][:2]:
                continue
            (x0, y0, h0), (x1, y1, h1) = pos[src], pos[k]
            if net.model[k].type.endswith("Detect"):          # straight in, at the level of the scale it serves
                p0, p1 = (x0 + W, y0), (x1, y0)
            elif x0 == x1:
                p0, p1 = (x0 + W / 2, y0 - h0 / 2 * (1 if y1 < y0 else -1)), (x1 + W / 2, y1 + h1 / 2 * (1 if y1 < y0 else -1))
            else:
                p0, p1 = (x0 + W if x1 > x0 else x0, y0), (x1 if x1 > x0 else x1 + W, y1)
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, lw=1,
                                         color="dimgray", connectionstyle="arc3,rad=0.08"))
    for part, c in cols.items():
        ax.text(c * (W + 0.9) + W / 2, 0.8, part, ha="center", fontsize=11, weight="bold")
    for i, s in enumerate(strides):
        ax.text(-0.25, -i * ROW, f"stride {s}\n{imgsz // s}x{imgsz // s}", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(-1.3, 4 * (W + 0.9)); ax.set_ylim(-4.5 * ROW, 1.2); ax.axis("off")
    ax.set_title(f"{name}: {df.params.sum() / 1e6:.2f} M parameters, input {imgsz}x{imgsz} "
                 "(each line: layer index, module, output channels x height x width)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"architecture_{name}.png", dpi=150)
    plt.show()
    return df

STRUCT = {n: model_structure(w, n) for n, w in [("yolov8n", "yolov8n.pt"), ("yolo11n", "yolo11n.pt")]}
# After training (Step 5.3), the same call on the fine-tuned model gives its exact size for the report:
# model_structure(RUNS / "C0_default_640" / "weights" / "best.pt", "yolov8n_finetuned")
```

What it saves (all in `results/finetune/`):
- **`architecture_yolov8n.png`** and **`architecture_yolo11n.png`**: block diagrams for the report's model section. Columns are backbone, top-down neck, bottom-up neck and head; rows are the feature-map resolution, and arrows show every skip connection.
- **`structure_yolov8n.csv`** and **`structure_yolo11n.csv`**: the full layer tables, for an appendix.

**Paper-style figures (the ones to put in the report).**
- **The script.** `architecture_figures.py` in the project folder draws the classic YOLO diagram:
  - 3-D blocks for Backbone, Neck and Head, with every skip connection;
  - a real UA-DETRAC frame as the input;
  - detail panels for the modules.
  - **YOLOv8n panels:** Conv and Bottleneck, C2f, SPPF, Detect.
  - **YOLO11n panels:** C3k2 with its C3k variant, C2PSA, SPPF, Detect (with the depthwise class branch).
- **Labels are read from the model, not typed by hand.** Each block carries its layer index, output channels and resolution, read from the model with forward hooks.
- **The detail panels follow the module code.** They were checked against `print(model)`: the C2f/C3k2 split-and-concat, the two residuals of PSABlock, the chained 5×5 pools of SPPF, and the Detect branch widths (box 64 = 4 × 16 DFL bins, class 80).
- **How to run it:**

```python
from architecture_figures import draw_architecture, draw_volumes
FRAME = IMG_ROOT / "MVI_40771" / "img00451.jpg"      # any test frame works as the "Input" picture
for w, n in [("yolov8n.pt", "YOLOv8n"), ("yolo11n.pt", "YOLO11n")]:
    print(draw_architecture(w, n, OUT, input_image=FRAME))   # whole network, paper style
    print(draw_volumes(w, n, OUT, input_image=FRAME))        # backbone as feature-map volumes (YOLOv1-paper style)
# -> results/finetune/architecture_paper_*.png and backbone_volumes_*.png (200 dpi)
```

- **The fine-tuned model:** `draw_architecture(RUNS / "C0_default_640" / "weights" / "best.pt", "YOLOv8n fine-tuned", OUT, input_image=FRAME)` draws it the same way. The title and the Detect class count then show 4 classes.
- **From a terminal:** `python architecture_figures.py` makes all four figures.

**The second figure, `backbone_volumes_*.png`.**
- **What it shows:** only the backbone, drawn the classic YOLOv1-paper way, with each stage as a feature-map volume:
  - red numbers: height = width (640 → 320 → 160 → 80 → 40 → 20);
  - black numbers: channels (3 → 16 → … → 256);
  - small cube: the 3×3 stride-2 kernel that produces the next stage;
  - text under each volume: the layers in that stage;
  - blue tags: the three maps handed to the neck (P3, P4, P5).
- **Why it is backbone-only:** this style can only draw a straight chain. The neck's upsampling, the Concat skips and the three detection outputs are what the paper-style figure is for, so use the two figures together.
- **Log scale:** box sides are on a log scale; drawn to scale, the 20×20 volume would be invisible. Say this in the caption; the figure's footnote already does.
- **Where to use it:** in the representation section (4.4) and for H3. Under each volume, it prints how wide a 13 px vehicle is in grid cells:
  - 1.6 cells at P3;
  - 0.8 at P4;
  - 0.4 at P5.

  So the smallest vehicles depend on P3, and 960 px input pushes them above one cell on more levels.

**Published figures of the same kind** (to compare with, or to cite if you show one instead of your own; credit the source in the caption):
- **YOLOv8, the widely reused 3-D block diagram:** drawn by GitHub user RangeKing and posted in Ultralytics issue #189 (https://github.com/ultralytics/ultralytics/issues/189). Most YOLOv8 papers redraw or credit this figure. The picture you showed is a simplified redraw of it.
- **YOLOv8, a full-page architecture figure:** Terven et al. [3].
- **YOLO11, architecture and module figures** (C3k2, SPPF, C2PSA): Khanam & Hussain [4], arXiv:2410.17725.
- **YOLO11 next to v8 and v5:** the overview "Ultralytics YOLO Evolution", arXiv:2510.09653.
- **Ultralytics' own flowchart of both generations:** https://docs.ultralytics.com/guides/yolo-architecture

Prefer your own figure. It shows the *nano* channel sizes you actually trained, it avoids copyright questions, and it is consistent with your tables. If you use a published one, say "adapted from [source]".

For an interactive, operator-level graph (every Conv/BN/SiLU), export the model with `YOLO("yolov8n.pt").export(format="onnx")` and open the `.onnx` file in Netron (netron.app). This is good for checking, but too detailed for the report.

**References for the models** (put the ones you use in the report's reference list):
1. G. Jocher, A. Chaurasia and J. Qiu, *Ultralytics YOLOv8*, version 8.0.0, 2023. Software, AGPL-3.0. https://github.com/ultralytics/ultralytics
2. G. Jocher and J. Qiu, *Ultralytics YOLO11*, version 11.0.0, 2024. Software, AGPL-3.0. https://github.com/ultralytics/ultralytics
3. J. Terven, D.-M. Córdova-Esparza and J.-A. Romero-González, "A Comprehensive Review of YOLO Architectures in Computer Vision: From YOLOv1 to YOLOv8 and YOLO-NAS," *Machine Learning and Knowledge Extraction*, 5(4), 1680–1716, 2023. doi:10.3390/make5040083. *(It includes a detailed YOLOv8 architecture diagram.)*
4. R. Khanam and M. Hussain, "YOLOv11: An Overview of the Key Architectural Enhancements," arXiv:2410.17725, 2024. *(It describes C3k2, SPPF and C2PSA.)*
5. M. Yaseen, "What is YOLOv8: An In-Depth Exploration of the Internal Features of the Next-Generation Object Detector," arXiv:2408.15857, 2024.
6. C.-Y. Wang et al., "CSPNet: A New Backbone that can Enhance Learning Capability of CNN," CVPR Workshops, 2020.
7. S. Liu et al., "Path Aggregation Network for Instance Segmentation," CVPR, 2018.
8. K. He et al., "Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition," IEEE TPAMI, 37(9), 2015.
9. X. Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection," NeurIPS, 2020. *(This is the DFL in the box loss.)*
10. C. Feng et al., "TOOD: Task-aligned One-stage Object Detection," ICCV, 2021. *(This is the Task-Aligned Assigner.)*
11. Z. Zheng et al., "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression," AAAI, 2020. *(This is the CIoU in the box loss.)*

Ultralytics publishes no peer-reviewed paper for YOLOv8 or YOLO11, so cite the software ([1], [2]) as the official source. Then cite [3]–[5] for the architecture descriptions, because examiners expect a published source for them. Say this openly in the report; it is a known limitation of these models' documentation.

**COCO numbers of the candidates** (from the Ultralytics docs, 640 px):

| Model | Year | Params (M) | FLOPs (B) | COCO mAP50-95 | Note |
|---|---|---:|---:|---:|---|
| YOLOv5nu | 2020 (anchor-free "u" update later) | 2.6 | 7.7 | 34.3 | older generation, lowest accuracy |
| **YOLOv8n** | 2023 | **3.2** | **8.7** | **37.3** | the most widely used and documented; main model here |
| YOLOv8s | 2023 | 11.2 | 28.6 | 44.9 | 3.3× the compute of v8n |
| YOLOv10n | 2024 | 2.3 | 6.7 | 39.5 | NMS-free (one box per object, no NMS step) |
| **YOLO11n** | 2024 | **2.6** | **6.5** | **39.5** | v8's successor; zero-shot reference here |
| YOLO11s | 2024 | 9.4 | 21.6 | 47.0 | 3.3× the compute of 11n |
| YOLO12n | 2025 | 2.6 | 7.5 | 40.6 | attention-centric design |
| YOLO26n | 2025–26 | 2.4 | 5.5 | 40.9 | newest; end-to-end, NMS-free by default |

**Why the nano ("n") size**
1. **The training budget.**
   - The core plan has 6 training runs of up to 50 epochs on a laptop RTX 4060 (8 GB), about 9–14 GPU hours.
   - An "s" model needs about 3.3× the compute, so the same plan would take roughly 30–45 hours. It would not fit the brief's ~60-hour workload, which also covers Tasks 1 and 3 and the report.
   - The brief itself says that building or training a large model is not necessary.
2. **The application.** Traffic CCTV runs continuously, often on edge devices with no big GPU. A nano model reaches 25+ FPS even on a CPU (Table 7), which is a realistic deployment target.
3. **The research question is about data, not capacity.**
   - The study changes *data processing* (augmentation, resolution, enhancement) one factor at a time. That works with any model size.
   - A small model actually shows the effect of data choices more clearly, because it cannot simply memorise its way past them.

**Why YOLOv8n and YOLO11n, and not the other generations**
- **YOLOv8n:**
  - It is the most documented and most cited modern YOLO, so the report can rely on published descriptions of its architecture and loss.
  - Every setting this guide uses has been checked on it: the freeze indices (backbone = layers 0–9, so `freeze=10`) and the training arguments.
  - It is a common baseline in recent vehicle-detection work, so your results are easy to place. Cite 1–2 such papers you actually read.
- **YOLO11n:**
  - It is v8's direct successor from the same library, with fewer parameters and +2.2 COCO mAP. That makes it the natural "is the newer architecture better?" check.
  - The zero-shot baseline already answered most of that question: on UA-DETRAC it is only +0.009 mAP50-95 better than v8n (0.607 vs 0.598). A gain on COCO does not automatically carry over to CCTV, which is itself a useful finding. That is why YOLO11n is a single replication run (X1), not a second full study.
- **Both run on exactly the same evaluation code.**
  - Both use the standard NMS post-processing that the fair protocol is defined with (conf 0.001, NMS IoU 0.7, max 300 detections).
  - So every difference you measure comes from the model or the data, never from the evaluation pipeline.

**Why the others were not chosen**
- **YOLOv5nu:** an older generation with the lowest COCO accuracy (34.3), superseded by v8. It adds nothing that v8n does not.
- **YOLOv10n and YOLO26n (NMS-free):**
  - Their heads output one box per object without NMS, which changes the post-processing the fair protocol is defined with. Zero-shot and fine-tuned numbers would then not be strictly comparable with the baseline.
  - Neither has a zero-shot baseline in this project, so every comparison would have to start over.
  - YOLO26 is also very new, with less published material to cite. Mention it as future work.
- **YOLO12n:** an attention-heavy design with more compute (7.5 vs 6.5 GFLOPs for 11n) for +1.1 COCO mAP. It has the same "no baseline" problem, and it does not change what this study asks.
- **Larger sizes (s, m, l, x) of any generation:** see the budget argument above. Training from scratch is ruled out as well, because 60 videos are far too few.
- **Other families:**
  - **RT-DETR (transformer):** heavier (its smallest version, "l", has about 32 M parameters) and slower to train.
  - **YOLO-World (open-vocabulary):** could name a "van" from a text prompt without training. It is a different research question (prompting instead of adaptation) and a possible extension.
- **1280 px input:** UA-DETRAC frames are only 960 px wide, so 1280 would only upscale.

In the report, keep this to one paragraph and one small table. The key arguments are budget, deployment speed, a well-documented baseline, an identical evaluation pipeline, and a research question about data, not architecture.

### 5.2 Training settings and experiments

| Setting | Value (identical for every run unless the matrix says otherwise) |
|---|---|
| Framework | Ultralytics 8.4.174, PyTorch (versions from Step 2) |
| Checkpoint origin | `yolov8n.pt` (COCO, from Ultralytics) |
| Classes | 4: car, bus, van, others |
| Trained layers | all (full fine-tune) |
| Optimizer | SGD, `lr0=0.01`, momentum 0.937, weight decay 5e-4, 3 warmup epochs, linear decay to `lr0 × 0.01` |
| Epochs | 50, early stopping with patience 15 |
| Batch | 32 at 640, 16 at 960. Ultralytics accumulates gradients to a nominal batch of 64, so the effective batch is the same at both sizes. |
| Input | letterbox, 640 (960 for C3) |
| Seed | 0 (`deterministic=True`); C0 is also run with seeds 1 and 2 |
| Checkpoint selection | `best.pt` = the epoch with the best validation fitness (mostly mAP50-95) |
| Choosing between configurations | validation class-agnostic mAP50-95 (Step 6.5), never the test set |

```python
def exp(name, aug="default", imgsz=640, data="raw", weights="yolov8n.pt", **extra):
    return dict(name=name, weights=weights, imgsz=imgsz, aug=aug, data=data, **extra)

EXPERIMENTS = [                                   # minimum viable plan first
    exp("C0_default_640"),                        # baseline configuration (seed 0)
    exp("C1_noaug_640", aug="none"),              # Task 1 configuration: no augmentation
    exp("C2_cctv_640", aug="cctv"),               # Task 1 configuration: CCTV-tailored augmentation
    exp("C3_default_960", imgsz=960),             # Task 1 configuration: resizing to the native width
    exp("C0_default_640_s1", seed=1),             # seed repeats of the baseline -> training-noise floor
    exp("C0_default_640_s2", seed=2),
]
if RUN_OPTIONAL:
    EXPERIMENTS += [
        exp("C4_clahe_640", data="clahe"),                  # enhancement: CLAHE on training AND test frames
        exp("X1_11n_default_640", weights="yolo11n.pt"),    # same configuration, the other model
        exp("X2_1cls_640", single_cls=True),                # label representation: one "vehicle" class
        exp("X3_frozen_640", freeze=10),                    # training strategy: backbone (layers 0-9) frozen
    ]
EXP = {e["name"]: e for e in EXPERIMENTS}
SINGLE_CLS = {e["name"] for e in EXPERIMENTS if e.get("single_cls")}
if any(e["data"] == "clahe" for e in EXPERIMENTS):
    DATA_YAMLS["clahe"] = make_clahe_copy()

def pre_of(label):
    return PRE[EXP[label]["data"]] if label in EXP else None

def factor_of(e):
    base = EXP["C0_default_640"]
    diff = [f"{k}={e.get(k)}" for k in sorted(set(e) | set(base)) if k != "name" and e.get(k) != base.get(k)]
    return ", ".join(diff) or "- (baseline)"

pd.DataFrame([{"name": e["name"], "changed vs C0": factor_of(e)} for e in EXPERIMENTS])
```

If time runs out, stop after `C3_default_960`. You will still have the baseline, three Task 1 configurations and the comparison with zero-shot.

### 5.3 Training loop (resumable)

Each run writes to `runs/finetune/<name>/`. A finished run gets a `DONE` marker and is skipped next time. An interrupted run (laptop closed, crash) resumes from its `last.pt`.

```python
def train_args(e):
    return dict(data=str(DATA_YAMLS[e["data"]]), epochs=EPOCHS, patience=PATIENCE, imgsz=e["imgsz"], batch=BATCH[e["imgsz"]],
                single_cls=e.get("single_cls", False), freeze=e.get("freeze"), optimizer=OPTIMIZER, lr0=LR0,
                seed=e.get("seed", SEED), deterministic=True, workers=WORKERS, device=DEVICE,
                project=str(RUNS), name=e["name"], exist_ok=True, plots=True, verbose=False, **AUG[e["aug"]]())

def train_experiment(e):
    run_dir = RUNS / e["name"]
    last, done = run_dir / "weights" / "last.pt", run_dir / "DONE"
    if done.exists():
        print(f"[skip] {e['name']} already finished"); return run_dir
    t0 = time.time()
    if last.exists():
        print(f"[resume] {e['name']}")
        YOLO(str(last)).train(resume=True)
    else:
        print(f"[train] {e['name']}: {factor_of(e)}")
        YOLO(e["weights"]).train(**train_args(e))
    done.write_text(f"finished {time.strftime('%Y-%m-%d %H:%M')} in {(time.time() - t0) / 60:.1f} min\n")
    return run_dir

for e in EXPERIMENTS:
    train_experiment(e)
```

**What to watch while it trains** (open `runs/finetune/<name>/results.png`):
- `train/box_loss` and `train/cls_loss` should fall steadily.
- Validation `metrics/mAP50-95(B)` should rise and then flatten. Early stopping ends the run 15 epochs after the last improvement.
- The log must say `optimizer: SGD(lr=0.01, ...)`. If it says "`optimizer=auto` found, ignoring 'lr0'", the setting did not reach the trainer.
- For C2, the log line starting `albumentations:` must list the CCTV transforms. For C0 and C1 it must list none.
- The validation mAP in these logs is Ultralytics' **average over the 4 classes** (for X2, the single class). The class-agnostic numbers in Step 6 are the ones to compare across runs.

**Time your first epoch** and write the real per-run times into your plan. The guide's estimates are approximate.

**Training summary and evidence figures** (training curves, and the real augmented batches):

```python
def training_summary():
    rows = []
    for e in EXPERIMENTS:
        f = RUNS / e["name"] / "results.csv"
        if f.exists():
            r = pd.read_csv(f); r.columns = [c.strip() for c in r.columns]
            best = r.loc[r["metrics/mAP50-95(B)"].idxmax()]
            done = RUNS / e["name"] / "DONE"
            rows.append({"name": e["name"], "epochs_run": len(r), "best_epoch": int(best["epoch"]),
                         "val_mAP50": best["metrics/mAP50(B)"], "val_mAP50-95 (4-class mean)": best["metrics/mAP50-95(B)"],
                         "time": done.read_text().strip() if done.exists() else ""})
    return pd.DataFrame(rows)

train_sum = training_summary()
train_sum.to_csv(OUT / "training_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for e in EXPERIMENTS:
    f = RUNS / e["name"] / "results.csv"
    if f.exists() and "_s" not in e["name"][-3:]:
        r = pd.read_csv(f); r.columns = [c.strip() for c in r.columns]
        axes[0].plot(r["epoch"], r["metrics/mAP50-95(B)"], label=e["name"])
        axes[1].plot(r["epoch"], r["val/box_loss"], label=e["name"])
axes[0].set_title("validation mAP50-95 (Ultralytics, class mean)"); axes[1].set_title("validation box loss")
for ax in axes:
    ax.set_xlabel("epoch"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=130); plt.show()

shown = [e["name"] for e in EXPERIMENTS if e["name"] in ("C0_default_640", "C1_noaug_640", "C2_cctv_640", "C4_clahe_640")
         and (RUNS / e["name"] / "train_batch1.jpg").exists()]
if shown:
    fig, axes = plt.subplots(1, len(shown), figsize=(6 * len(shown), 6), squeeze=False)
    for ax, n in zip(axes[0], shown):
        ax.imshow(plt.imread(str(RUNS / n / "train_batch1.jpg"))); ax.set_title(n); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "augmented_batches.png", dpi=100); plt.show()
train_sum.round(3)
```

---

## Step 6 (Task 2): Evaluation with the same fair protocol

Every model, zero-shot or fine-tuned, is scored on the **same 5,625 test frames** (40 test videos, every 10th frame) with the **same rules** as the baseline:
- raw frames, plus CLAHE for the C4 model, whose preprocessing is part of the model;
- predictions and ground truth with more than 50% of their area inside ignored regions are dropped after inference;
- conf 0.001, NMS IoU 0.7, max 300 detections, at the model's training `imgsz`;
- torchmetrics/pycocotools metrics, plus bootstrap CIs over whole videos.

Two outputs are evaluated:
- **Boxes** (Steps 6.2–6.5): class-agnostic, with agnostic NMS.
- **Labels** (Step 6.6): class-aware AP, label accuracy and confusion matrices.

Zero-shot models keep COCO's vehicle classes only. Fine-tuned models keep everything (`classes=None`).

### 6.1 Test data and helpers

```python
VEHICLE_COCO_IDS = [2, 3, 5, 7]

def seq_of(lbl_path):
    return Path(lbl_path).stem.rsplit("_", 1)[0]

with open(WORK / "detrac_yolo_eval" / "samples.csv", newline="") as f:
    test_samples = []
    for _, lbl, cond in csv.reader(f):
        seq, num = Path(lbl).stem.rsplit("_", 1)
        test_samples.append((IMG_ROOT / seq / f"img{int(num):05d}.jpg", Path(lbl), cond))
if SMOKE:
    test_samples = test_samples[::56]
assert all(p.exists() for p, _, _ in test_samples[::25]), "raw test frames missing"

TEST_II = {}
for x in test_xmls:
    s = read_sequence(x)
    h, w = cv2.imread(str(next((IMG_ROOT / s["name"]).glob("*.jpg")))).shape[:2]
    TEST_II[s["name"]] = np.pad(ignored_mask(s["ignored"], h, w).astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

def group_of(img_p, lbl_p, cond):
    return seq_of(lbl_p)                      # bootstrap unit: the whole video

def load_gt(label_path, w, h):
    boxes = []
    if Path(label_path).exists():
        for line in Path(label_path).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

def load_inputs(paths, pre):
    # file paths for raw models; preprocessed BGR arrays for models with preprocessing (C4)
    return [str(p) for p in paths] if pre is None else [pre(cv2.imread(str(p))) for p in paths]

print(len(test_samples), "UA-DETRAC test frames from", len({seq_of(l) for _, l, _ in test_samples}), "videos")
```

### 6.2 Predictor

A *predictor* takes image paths and returns `(boxes_xyxy, scores, (h, w))` per image.

```python
def yolo_predictor(weights, imgsz, classes, pre=None):
    model = YOLO(str(weights))
    def run(paths):
        rs = model.predict(load_inputs(paths, pre), imgsz=imgsz, conf=CONF, iou=0.7, max_det=300,
                           classes=classes, agnostic_nms=True, device=DEVICE, verbose=False)
        return [(r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.orig_shape) for r in rs]
    return run
```

### 6.3 Evaluator with match records

`evaluate()` returns torchmetrics scores per condition, plus per-image **match records** for the bootstrap.
- Each record also holds the COCO "small" matching, so AP_small gets a CI as well.
- COCO rules for "small": ground truth larger than 32×32 px is *ignored*, not counted as missed.

```python
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

IOU_THRS = np.linspace(0.5, 0.95, 10)
SMALL_MAX = 32 ** 2
BATCH_EVAL = 16

def ioa_ignored(xyxy, seq):
    ii = TEST_II.get(seq)
    return np.zeros(len(xyxy)) if ii is None else ioa_in_mask(xyxy, ii)

def match_records(pb, ps, gt):
    # COCO-style greedy matching at IoU 0.50:0.95 for all objects and for the 'small' area range.
    s = ps.numpy().astype(np.float64)
    o = np.argsort(-s, kind="mergesort"); s = s[o]
    pb = pb[torch.from_numpy(o)]
    n, T = len(s), len(IOU_THRS)
    tp, tp_s, ign_s = np.zeros((n, T), bool), np.zeros((n, T), bool), np.zeros((n, T), bool)
    g_area = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).numpy()
    g_ign = g_area > SMALL_MAX                                   # large GT ignored for AP_small
    if n and len(gt):
        iou = box_iou(pb, gt).numpy()
        cand = np.where(iou.max(1) >= IOU_THRS[0])[0]
        for ti, t in enumerate(IOU_THRS):
            taken_all, taken_s = np.zeros(len(gt), bool), np.zeros(len(gt), bool)
            for d in cand:
                row = iou[d]
                ok = ~taken_all & (row >= t)                     # all-objects matching
                if ok.any():
                    g = int(np.where(ok, row, -1).argmax()); taken_all[g] = True; tp[d, ti] = True
                ok = ~taken_s & (row >= t)                       # small-range matching: non-ignored GT first
                pick = ok & ~g_ign if (ok & ~g_ign).any() else ok
                if pick.any():
                    g = int(np.where(pick, row, -1).argmax()); taken_s[g] = True
                    tp_s[d, ti] = not g_ign[g]; ign_s[d, ti] = g_ign[g]
    d_area = ((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])).numpy() if n else np.zeros(0)
    ign_s |= (~tp_s & ~ign_s) & (d_area > SMALL_MAX)[:, None]   # unmatched large detections ignored
    return {"s": s, "tp": tp, "tp_s": tp_s, "ign_s": ign_s, "n_gt": len(gt), "n_gt_s": int((~g_ign).sum())}

def new_metric():
    return MeanAveragePrecision(box_format="xyxy", iou_type="bbox", max_detection_thresholds=[1, 100, 300])

def evaluate(label, predictor, samples, dataset, ignore=True):
    conds = sorted({c for _, _, c in samples})
    metrics = {k: new_metric() for k in conds + (["all"] if len(conds) > 1 else [])}
    records, t_pred, n_img = [], 0.0, 0
    for i in tqdm(range(0, len(samples), BATCH_EVAL), desc=f"{label} | {dataset}", mininterval=10):
        chunk = samples[i:i + BATCH_EVAL]
        t0 = time.time(); preds = predictor([s[0] for s in chunk]); t_pred += time.time() - t0; n_img += len(chunk)
        for (img_p, lbl_p, cond), (pb, ps, (h, w)) in zip(chunk, preds):
            gt = load_gt(lbl_p, w, h)
            if ignore and cond in WEATHER:
                seq = seq_of(lbl_p)
                kp = torch.from_numpy(ioa_ignored(pb, seq) <= 0.5); kg = torch.from_numpy(ioa_ignored(gt, seq) <= 0.5)
                pb, ps, gt = pb[kp], ps[kp], gt[kg]
            for k in (cond, "all"):
                if k in metrics:
                    metrics[k].update([{"boxes": pb, "scores": ps, "labels": torch.zeros(len(pb), dtype=torch.long)}],
                                      [{"boxes": gt, "labels": torch.zeros(len(gt), dtype=torch.long)}])
            rec = match_records(pb, ps, gt); rec.update(group=group_of(img_p, lbl_p, cond), cond=cond)
            records.append(rec)
    rows = []
    for k, m in metrics.items():
        r = {name: float(v) for name, v in m.compute().items() if v.numel() == 1}
        rows.append({"label": label, "dataset": dataset, "condition": k,
                     "frames": sum(1 for s in samples if k in ("all", s[2])),
                     "mAP50": r["map_50"], "mAP50-95": r["map"], "mAP75": r["map_75"], "AP_small": r["map_small"],
                     "AP_medium": r["map_medium"], "AP_large": r["map_large"], "recall@300": r.get("mar_300", np.nan),
                     "ms_per_img_eval": 1000 * t_pred / max(n_img, 1)})
    return rows, records
```

### 6.4 Bootstrap: AP from records, and paired comparisons

`ap_from()` recomputes COCO AP from the match records, with one weight per video. It follows pycocotools' conventions: **mAP50-95 counts the top 100 detections per image**, while mAP50 and AP_small count up to 300.

`compare(A, B)` resamples **whole videos**, stratified by weather, 1,000 times. It applies the same resample to both models and returns the difference **B − A** with a 95% CI.

```python
N_BOOT = 100 if SMOKE else 1000
RS = np.linspace(0, 1, 101)

def prep(records):
    groups = sorted({r["group"] for r in records}); gi = {g: i for i, g in enumerate(groups)}
    cat = lambda k: np.concatenate([r[k] for r in records]) if records else np.zeros(0)
    s = cat("s"); o = np.argsort(-s, kind="mergesort")
    g = np.concatenate([np.full(len(r["s"]), gi[r["group"]]) for r in records]).astype(np.int64)
    n_gt, n_gt_s = np.zeros(len(groups)), np.zeros(len(groups))
    for r in records:
        n_gt[gi[r["group"]]] += r["n_gt"]; n_gt_s[gi[r["group"]]] += r["n_gt_s"]
    T = len(IOU_THRS)
    rank = np.concatenate([np.arange(len(r["s"])) for r in records])   # score rank within its image
    return {"g": g[o], "rank": rank[o], "tp": cat("tp").reshape(-1, T)[o], "tp_s": cat("tp_s").reshape(-1, T)[o],
            "ign_s": cat("ign_s").reshape(-1, T)[o], "n_gt": n_gt, "n_gt_s": n_gt_s, "groups": groups,
            "cond": {r["group"]: r["cond"] for r in records}}

def _ap(tp, valid, w, npos):
    if npos <= 0 or len(tp) == 0:
        return np.nan
    wv = w[:, None] * valid
    tpc = np.cumsum(wv * tp, axis=0, dtype=np.float64); allc = np.cumsum(wv, axis=0, dtype=np.float64)
    rec = tpc / npos
    prec = np.maximum.accumulate((tpc / np.maximum(allc, np.spacing(1)))[::-1], axis=0)[::-1]
    aps = []
    for t in range(tp.shape[1]):
        idx = np.searchsorted(rec[:, t], RS, side="left")
        aps.append(np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1), t], 0.0).mean())
    return np.array(aps)

def ap_from(P, wg):
    w = wg[P["g"]].astype(np.float32)
    npos, npos_s = float((wg * P["n_gt"]).sum()), float((wg * P["n_gt_s"]).sum())
    a300 = _ap(P["tp"], np.ones_like(P["tp"]), w, npos)
    a100 = _ap(P["tp"], np.broadcast_to((P["rank"] < 100)[:, None], P["tp"].shape), w, npos)
    a_s = _ap(P["tp_s"], ~P["ign_s"], w, npos_s)
    val = lambda a, f: f(a) if isinstance(a, np.ndarray) else np.nan
    return {"mAP50": val(a300, lambda a: a[0]), "mAP50-95": val(a100, np.mean), "AP_small": val(a_s, np.mean)}

def compare(recs_a, recs_b, label_a, label_b, dataset):
    Pa, Pb = prep(recs_a), prep(recs_b)
    assert Pa["groups"] == Pb["groups"], "A and B must be evaluated on the same frames"
    strata = {}
    for i, g in enumerate(Pa["groups"]):
        strata.setdefault(Pa["cond"][g], []).append(i)
    strata = {c: np.array(ix) for c, ix in strata.items()}
    rng = np.random.default_rng(SEED)
    ones = np.ones(len(Pa["groups"]))
    pa, pb = ap_from(Pa, ones), ap_from(Pb, ones)
    draws = []
    for _ in range(N_BOOT):
        wg = np.zeros(len(Pa["groups"]))
        for ix in strata.values():                                   # resample videos within each weather
            np.add.at(wg, ix[rng.integers(0, len(ix), len(ix))], 1)
        a, b = ap_from(Pa, wg), ap_from(Pb, wg)
        draws.append({k: (a[k], b[k], b[k] - a[k]) for k in a})
    rows = []
    for k in pa:
        arr = np.array([d[k] for d in draws])
        lo_b, hi_b = np.nanpercentile(arr[:, 1], [2.5, 97.5]); lo_d, hi_d = np.nanpercentile(arr[:, 2], [2.5, 97.5])
        rows.append({"dataset": dataset, "A": label_a, "B": label_b, "metric": k, "A_point": pa[k], "B_point": pb[k],
                     "B_ci_lo": lo_b, "B_ci_hi": hi_b, "diff": pb[k] - pa[k], "diff_ci_lo": lo_d, "diff_ci_hi": hi_d,
                     "significant": bool(lo_d > 0 or hi_d < 0)})
    return rows
```

### 6.5 Run all box evaluations, and choose BEST on validation

This cell evaluates:
- the zero-shot references R0 (YOLOv8n and YOLO11n, at 640 and 960) on the test set;
- every fine-tuned `best.pt`, at its training size, on the **test set** and on the **6 validation videos** (dataset `VAL`). Their ignored regions are already painted black and their labels filtered.

**`BEST` is the 4-class configuration with the highest validation mAP50-95.** It is used for the confusion matrix, the qualitative and failure figures, and the inference demo. Results are cached in `OUT/records/`, so a rerun only evaluates new models. The cell then checks that the bootstrap code agrees with torchmetrics.

```python
REC_DIR = OUT / "records"; REC_DIR.mkdir(exist_ok=True)
RESULTS, RECORDS = [], {}

def run_eval(label, predictor_fn, samples, dataset, ignore=True):
    if (label, dataset) in RECORDS:
        return
    f = REC_DIR / f"{label}__{dataset}.pkl"
    if f.exists():
        rows, recs = pickle.loads(f.read_bytes())
    else:
        rows, recs = evaluate(label, predictor_fn(), samples, dataset, ignore)
        f.write_bytes(pickle.dumps((rows, recs)))
    RESULTS.extend(rows); RECORDS[(label, dataset)] = recs

ZS = {f"E0_{w[:-3]}_zeroshot_{z}": (w, z) for w in ("yolov8n.pt", "yolo11n.pt") for z in (640, 960)}
for label, (w, z) in ZS.items():
    run_eval(label, lambda w=w, z=z: yolo_predictor(w, z, VEHICLE_COCO_IDS), test_samples, "UA-DETRAC")

val_imgs = sorted((TRAIN_DIR / "images" / "val").glob("*.jpg"))
val_samples = [(p, TRAIN_DIR / "labels" / "val" / f"{p.stem}.txt", "val") for p in val_imgs]
for e in EXPERIMENTS:
    best = RUNS / e["name"] / "weights" / "best.pt"
    if best.exists():
        for ds, smp, ign in (("UA-DETRAC", test_samples, True), ("VAL", val_samples, False)):
            run_eval(e["name"], lambda b=best, z=e["imgsz"], p=pre_of(e["name"]): yolo_predictor(b, z, None, p), smp, ds, ign)

res = pd.DataFrame(RESULTS)
OVERALL = ["all", "val"]
for (label, ds), recs in RECORDS.items():          # validate the bootstrap AP against torchmetrics
    P = prep(recs); mine = ap_from(P, np.ones(len(P["groups"])))
    ref = res[(res.label == label) & (res.dataset == ds) & res.condition.isin(OVERALL)].iloc[0]
    for k in ("mAP50", "mAP50-95", "AP_small"):
        assert abs(mine[k] - ref[k]) < 0.01, f"{label} {ds} {k}: {mine[k]:.4f} vs torchmetrics {ref[k]:.4f}"
print("bootstrap AP matches torchmetrics for", len(RECORDS), "evaluations")
res.to_csv(OUT / "finetune_results.csv", index=False)

val_res = res[(res.dataset == "VAL") & ~res.label.isin(SINGLE_CLS)]
BEST = val_res.sort_values("mAP50-95").label.iloc[-1] if len(val_res) else None
print("BEST (chosen by VALIDATION mAP50-95):", BEST)
display(val_res[["label", "mAP50", "mAP50-95", "AP_small"]].sort_values("mAP50-95", ascending=False).round(3))
res[(res.dataset == "UA-DETRAC") & (res.condition == "all")][["label", "mAP50", "mAP50-95", "mAP75", "AP_small", "recall@300"]].round(3)
```

**Seed noise.** C0 was trained with 3 seeds, and their spread on the test set shows how far a result moves from training randomness alone. A difference between two configurations that is smaller than this spread is **not** an improvement, even if its bootstrap CI excludes 0. The bootstrap only covers the choice of test videos.

```python
seed_runs = [n for n in ("C0_default_640", "C0_default_640_s1", "C0_default_640_s2") if n in set(res.label)]
seed_tab = res[(res.dataset == "UA-DETRAC") & (res.condition == "all") & res.label.isin(seed_runs)][
    ["label", "mAP50", "mAP50-95", "AP_small", "recall@300"]]
spread = seed_tab.drop(columns="label").agg(["mean", "std", "min", "max"])
spread.to_csv(OUT / "seed_spread.csv")
display(seed_tab.round(3)); spread.round(4)
```

### 6.6 Labels: class-aware AP, label accuracy and confusion matrices

This mirrors the baseline's Step 8.5.

- **Comparable protocol (car, bus, others), for every model:**
  - Van ground truth is left out, and a prediction whose best match (IoU ≥ 0.5) is a van is ignored.
  - Zero-shot COCO classes are mapped: car → car, bus → bus, truck → others.
- **Full protocol (car, bus, van, others), for fine-tuned models only:** all four classes are scored.
- **Label accuracy:**
  - Detections with confidence ≥ 0.25 are matched to ground truth by box (IoU ≥ 0.5). Label accuracy is the share of matched vehicles with the right class.
  - **Balanced accuracy** is the mean of the per-class accuracies.
  - Vehicles that are not found appear in the "missed" column, separate from naming errors.
- **Paired bootstrap** over videos gives CIs for the differences in "others" accuracy and balanced accuracy.

The single-class model X2 has no labels and is skipped here.

```python
ZS_COCO_TO_ID = {2: CLASS_ID["car"], 5: CLASS_ID["bus"], 7: CLASS_ID["others"], 3: 4}   # 4 = "motorcycle" (wrong)
PRED_NAMES = DETRAC_NAMES + ["motorcycle"]
VAN = CLASS_ID["van"]
LBL_DIR = REC_DIR / "labels"; LBL_DIR.mkdir(exist_ok=True)

def load_gt_cls(label_path, w, h):
    rows = [l.split() for l in Path(label_path).read_text().splitlines() if len(l.split()) >= 5] if Path(label_path).exists() else []
    c = torch.tensor([int(float(r[0])) for r in rows], dtype=torch.long)
    v = torch.tensor([[float(x) for x in r[1:5]] for r in rows], dtype=torch.float32).reshape(-1, 4)
    return torch.stack([(v[:, 0] - v[:, 2] / 2) * w, (v[:, 1] - v[:, 3] / 2) * h,
                        (v[:, 0] + v[:, 2] / 2) * w, (v[:, 1] + v[:, 3] / 2) * h], 1), c

def greedy_match(pb, gt, thr=0.5):
    # predictions sorted by score -> matched GT index per prediction (-1 if none), by box only
    m = np.full(len(pb), -1)
    if len(pb) and len(gt):
        iou = box_iou(pb, gt).numpy(); taken = np.zeros(len(gt), bool)
        for d in range(len(pb)):
            row = np.where(taken, -1.0, iou[d]); g = int(row.argmax())
            if row[g] >= thr:
                taken[g] = True; m[d] = g
    return m

def not_on_van(pb, gt, gc):
    if not len(pb) or not len(gt):
        return torch.ones(len(pb), dtype=torch.bool)
    iou = box_iou(pb, gt)
    return ~((iou.max(1).values >= 0.5) & (gc[iou.argmax(1)] == VAN))

def evaluate_labels(label, weights, imgsz, zero_shot, samples, pre=None):
    f = LBL_DIR / f"{label}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    model = YOLO(str(weights))
    mk = lambda: MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True,
                                      max_detection_thresholds=[1, 100, 300])
    m3, m4 = mk(), (None if zero_shot else mk())
    to_id = (lambda c: ZS_COCO_TO_ID[int(c)]) if zero_shot else (lambda c: int(c))
    kw = dict(imgsz=imgsz, conf=CONF, iou=0.7, max_det=300, device=DEVICE, verbose=False,
              classes=VEHICLE_COCO_IDS if zero_shot else None)
    pairs = []
    for i in tqdm(range(0, len(samples), BATCH_EVAL), desc=f"labels | {label}", mininterval=10):
        chunk = samples[i:i + BATCH_EVAL]; inputs = load_inputs([s[0] for s in chunk], pre)
        r_cls = model.predict(inputs, agnostic_nms=False, **kw)      # per-class NMS: class-aware AP
        r_agn = model.predict(inputs, agnostic_nms=True, **kw)       # one box per object: label accuracy
        for (img_p, lbl_p, cond), rc, ra in zip(chunk, r_cls, r_agn):
            h, w = rc.orig_shape; seq = seq_of(lbl_p)
            gt, gc = load_gt_cls(lbl_p, w, h)
            kg = torch.from_numpy(ioa_ignored(gt, seq) <= 0.5); gt, gc = gt[kg], gc[kg]
            pb, ps = rc.boxes.xyxy.cpu(), rc.boxes.conf.cpu()
            pid = torch.tensor([to_id(c) for c in rc.boxes.cls.cpu()], dtype=torch.long)
            k = torch.from_numpy(ioa_ignored(pb, seq) <= 0.5); pb, ps, pid = pb[k], ps[k], pid[k]
            k3, nv = not_on_van(pb, gt, gc), gc != VAN
            m3.update([{"boxes": pb[k3], "scores": ps[k3], "labels": pid[k3]}], [{"boxes": gt[nv], "labels": gc[nv]}])
            if m4 is not None:
                m4.update([{"boxes": pb, "scores": ps, "labels": pid}], [{"boxes": gt, "labels": gc}])
            pb, ps = ra.boxes.xyxy.cpu(), ra.boxes.conf.cpu()
            pid = torch.tensor([to_id(c) for c in ra.boxes.cls.cpu()], dtype=torch.long)
            k = (ps >= LABEL_CONF) & torch.from_numpy(ioa_ignored(pb, seq) <= 0.5)
            o = torch.argsort(ps[k], descending=True); pb, pid = pb[k][o], pid[k][o]
            found = {int(g): PRED_NAMES[int(pid[d])] for d, g in enumerate(greedy_match(pb, gt)) if g >= 0}
            pairs += [(seq, cond, DETRAC_NAMES[int(gc[g])], found.get(g, "missed")) for g in range(len(gt))]
    rows = []
    for proto, m, keep in (("3-class (van excluded)", m3, ("car", "bus", "others")), ("4-class", m4, DETRAC_NAMES)):
        if m is None:
            continue
        r = m.compute()
        ap = dict(zip(r["classes"].tolist(), r["map_per_class"].tolist()))
        row = {"label": label, "protocol": proto, **{f"AP50-95 {n}": ap.get(CLASS_ID[n], np.nan) for n in keep}}
        row["mean AP50-95"] = float(np.nanmean([row[f"AP50-95 {n}"] for n in keep]))
        rows.append(row)
    out = (rows, pd.DataFrame(pairs, columns=["seq", "condition", "true", "pred"]))
    f.write_bytes(pickle.dumps(out))
    return out

def label_acc(pairs, classes):
    d = pairs[pairs.true.isin(classes) & (pairs.pred != "missed")]
    per = {c: float((d[d.true == c].pred == c).mean()) if (d.true == c).any() else np.nan for c in classes}
    return {**per, "overall": float((d.pred == d.true).mean()) if len(d) else np.nan, "balanced": float(np.nanmean(list(per.values())))}

def compare_labels(pa, pb, label_a, label_b, classes=("car", "bus", "others")):
    # paired bootstrap over whole videos (stratified by weather) for the differences in label accuracy
    classes = tuple(classes)
    vids = sorted(set(map(tuple, pa[["condition", "seq"]].drop_duplicates().values)))
    vi = {v: i for i, v in enumerate(vids)}
    def counts(p):
        d = p[p.true.isin(classes) & (p.pred != "missed")]
        ok, n = np.zeros((len(vids), len(classes))), np.zeros((len(vids), len(classes)))
        for (c, s, t), g in d.groupby(["condition", "seq", "true"]):
            j = classes.index(t); ok[vi[(c, s)], j] = (g.pred == t).sum(); n[vi[(c, s)], j] = len(g)
        return ok, n
    (oa, na), (ob, nb) = counts(pa), counts(pb)
    def acc(ok, n, wv):
        tot = wv @ n
        per = np.where(tot > 0, (wv @ ok) / np.maximum(tot, 1e-12), np.nan)
        return {**dict(zip(classes, per)), "balanced": float(np.nanmean(per))}
    strata = {}
    for (c, s), i in vi.items():
        strata.setdefault(c, []).append(i)
    ones = np.ones(len(vids)); a0, b0 = acc(oa, na, ones), acc(ob, nb, ones)
    rng = np.random.default_rng(SEED); draws = []
    for _ in range(N_BOOT):
        wv = np.zeros(len(vids))
        for ix in strata.values():
            np.add.at(wv, np.array(ix)[rng.integers(0, len(ix), len(ix))], 1)
        a, b = acc(oa, na, wv), acc(ob, nb, wv)
        draws.append({k: b[k] - a[k] for k in a})
    rows = []
    for k in ("others", "balanced"):
        lo, hi = np.nanpercentile([d[k] for d in draws], [2.5, 97.5])
        rows.append({"A": label_a, "B": label_b, "classes": ", ".join(classes), "metric": f"label accuracy: {k}",
                     "A_point": a0[k], "B_point": b0[k], "diff": b0[k] - a0[k], "diff_ci_lo": lo, "diff_ci_hi": hi,
                     "significant": bool(lo > 0 or hi < 0)})
    return rows

LABEL_MODELS = [(label, w, z, True, None) for label, (w, z) in ZS.items()]
LABEL_MODELS += [(e["name"], RUNS / e["name"] / "weights" / "best.pt", e["imgsz"], False, pre_of(e["name"]))
                 for e in EXPERIMENTS if e["name"] not in SINGLE_CLS and (RUNS / e["name"] / "weights" / "best.pt").exists()]
LBL_ROWS, PAIRS = [], {}
for label, w, z, zs, pre in LABEL_MODELS:
    rows, PAIRS[label] = evaluate_labels(label, w, z, zs, test_samples, pre)
    LBL_ROWS += rows
lbl = pd.DataFrame(LBL_ROWS)
acc_tab = pd.DataFrame([{"label": n, "classes": "car, bus, others", **label_acc(p, ["car", "bus", "others"])} for n, p in PAIRS.items()]
                       + [{"label": n, "classes": "car, bus, van, others", **label_acc(p, DETRAC_NAMES)}
                          for n, p in PAIRS.items() if not n.startswith("E0_")])
lbl.to_csv(OUT / "label_results.csv", index=False); acc_tab.to_csv(OUT / "label_accuracy.csv", index=False)
display(lbl.round(3)); acc_tab.round(3)
```

**Paired label comparisons.** Each fine-tuned model is compared against zero-shot of the same model at the same size, using 3 classes. Each Task 1 configuration is also compared against C0, using all 4 classes.

```python
def zs_of(name, z):
    m = "yolo11n" if name in EXP and EXP[name]["weights"].startswith("yolo11n") else "yolov8n"
    return f"E0_{m}_zeroshot_{z}"

L_Q = [(zs_of(e["name"], e["imgsz"]), e["name"], ("car", "bus", "others")) for e in EXPERIMENTS if e["name"] in PAIRS]
L_Q += [("C0_default_640", n, tuple(DETRAC_NAMES)) for n in ("C1_noaug_640", "C2_cctv_640", "C3_default_960", "C4_clahe_640", "X3_frozen_640")]
lcmp = pd.DataFrame([r for a, b, cl in L_Q if a in PAIRS and b in PAIRS for r in compare_labels(PAIRS[a], PAIRS[b], a, b, cl)])
lcmp.to_csv(OUT / "label_comparisons.csv", index=False)
lcmp.round(3)
```

### 6.7 Paired box comparisons: the experiment table for the report

Each row answers one question. Both sides use the same test frames and the same video resamples. `diff` is **B − A**.

```python
QUESTIONS = [
    ("E0_yolov8n_zeroshot_640", "C0_default_640", "H1: fine-tuned baseline (C0) vs zero-shot, 640"),
    ("C0_default_640", "C1_noaug_640",            "H2: no augmentation (C1) vs default (C0)"),
    ("C0_default_640", "C2_cctv_640",             "H2: CCTV augmentation (C2) vs default (C0)"),
    ("C1_noaug_640", "C2_cctv_640",               "H2: CCTV augmentation (C2) vs none (C1)"),
    ("C0_default_640", "C3_default_960",          "H3: 960 px (C3) vs 640 px (C0)"),
    ("E0_yolov8n_zeroshot_960", "C3_default_960", "H3: fine-tuned vs zero-shot, both 960"),
    ("C0_default_640", "C4_clahe_640",            "H4: CLAHE (C4) vs none (C0)"),
    ("E0_yolo11n_zeroshot_640", "X1_11n_default_640", "X1: YOLO11n fine-tuned vs zero-shot, 640"),
    ("C0_default_640", "X1_11n_default_640",      "X1: YOLO11n vs YOLOv8n, same configuration"),
    ("X2_1cls_640", "C0_default_640",             "X2: 4 classes vs single class (cost of labels on boxes)"),
    ("C0_default_640", "X3_frozen_640",           "X3: backbone frozen vs full fine-tune"),
]
have = lambda a, b: (a, "UA-DETRAC") in RECORDS and (b, "UA-DETRAC") in RECORDS
cmp = pd.DataFrame([dict(r, question=q) for a, b, q in QUESTIONS if have(a, b)
                    for r in compare(RECORDS[(a, "UA-DETRAC")], RECORDS[(b, "UA-DETRAC")], a, b, "UA-DETRAC")])
cmp.to_csv(OUT / "comparisons.csv", index=False)

# per weather: does the gain concentrate where the configuration should help (H2: rain/night; H4: night)?
wrows = []
for a, b, q in QUESTIONS[:7]:
    if have(a, b):
        for w in WEATHER:
            ra = [r for r in RECORDS[(a, "UA-DETRAC")] if r["cond"] == w]; rb = [r for r in RECORDS[(b, "UA-DETRAC")] if r["cond"] == w]
            if ra:
                wrows += [dict(r, question=q, condition=w) for r in compare(ra, rb, a, b, "UA-DETRAC")]
cmp_w = pd.DataFrame(wrows)
cmp_w.to_csv(OUT / "comparisons_by_weather.csv", index=False)
cmp[cmp.metric.isin(["mAP50-95", "AP_small"])][["question", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant"]].round(3)
```

### 6.8 Optional: how much general knowledge is forgotten (Ultralytics issue #10038)

This check is cheap and gives a direct answer to the professor's reference.
- **Images:** the 5,000 COCO val2017 photos. They are ordinary scenes, not CCTV.
- **Score:** class-agnostic mAP50-95 for **car, bus and truck** boxes. Crowd annotations and boxes inside them are ignored.
- **Models compared:** zero-shot YOLOv8n (trained on COCO, so in-domain) against the fine-tuned C0 (and X3, if it was trained), all at 640.

A drop shows how much the model specialised to CCTV. In the discussion, compare X3 (frozen backbone), the setting that issue #10038 suggests, with C0.

Caveat: COCO labels vans as car or truck, which matches class-agnostic scoring. Motorcycles are not scored.

```python
def coco_forgetting():
    coco = DATA_ROOT.parent / "coco"; coco.mkdir(parents=True, exist_ok=True)
    ann_f, img_dir = coco / "annotations" / "instances_val2017.json", coco / "val2017"
    for url, check in (("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_f),
                       ("http://images.cocodataset.org/zips/val2017.zip", img_dir)):
        if not check.exists():
            z = coco / Path(url).name
            if not z.exists():
                torch.hub.download_url_to_file(url, str(z))
            with zipfile.ZipFile(z) as zf:
                members = [m for m in zf.namelist() if "instances_val2017" in m] if "annotations" in url else None
                zf.extractall(coco, members=members)
            z.unlink()
    ann = json.loads(ann_f.read_text())
    VEH = {3, 6, 8}                                           # COCO category ids of car, bus, truck
    gt, crowd = {}, {}
    for a in ann["annotations"]:
        if a["category_id"] in VEH:
            x, y, w, h = a["bbox"]
            (crowd if a.get("iscrowd") else gt).setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    images = sorted(ann["images"], key=lambda im: im["id"])[: (100 if SMOKE else None)]
    models = [("E0_yolov8n_zeroshot_640", "yolov8n.pt", [2, 5, 7], None)]
    models += [(n, RUNS / n / "weights" / "best.pt", None, pre_of(n)) for n in ("C0_default_640", "X3_frozen_640")
               if (RUNS / n / "weights" / "best.pt").exists()]
    rows = []
    for label, w, classes, pre in models:
        model, m = YOLO(str(w)), new_metric()
        for i in tqdm(range(0, len(images), BATCH_EVAL), desc=f"COCO | {label}", mininterval=10):
            chunk = images[i:i + BATCH_EVAL]
            rs = model.predict(load_inputs([img_dir / im["file_name"] for im in chunk], pre), imgsz=640, conf=CONF, iou=0.7,
                               max_det=300, classes=classes, agnostic_nms=True, device=DEVICE, verbose=False)
            for im, r in zip(chunk, rs):
                pb, ps = r.boxes.xyxy.cpu(), r.boxes.conf.cpu()
                cr = torch.tensor(crowd.get(im["id"], []), dtype=torch.float32).reshape(-1, 4)
                if len(cr) and len(pb):                       # drop detections lying inside crowd regions
                    inter = (torch.min(pb[:, None, 2:], cr[None, :, 2:]) - torch.max(pb[:, None, :2], cr[None, :, :2])).clamp(min=0).prod(2)
                    k = (inter / ((pb[:, 2:] - pb[:, :2]).prod(1, keepdim=True) + 1e-9)).max(1).values <= 0.5
                    pb, ps = pb[k], ps[k]
                g = torch.tensor(gt.get(im["id"], []), dtype=torch.float32).reshape(-1, 4)
                m.update([{"boxes": pb, "scores": ps, "labels": torch.zeros(len(pb), dtype=torch.long)}],
                         [{"boxes": g, "labels": torch.zeros(len(g), dtype=torch.long)}])
        r = m.compute()
        rows.append({"label": label, "images": len(images), "mAP50": float(r["map_50"]), "mAP50-95": float(r["map"]),
                     "AP_small": float(r["map_small"])})
    out = pd.DataFrame(rows); out.to_csv(OUT / "forgetting_coco.csv", index=False)
    return out

if RUN_FORGETTING:
    display(coco_forgetting().round(3))
```

### 6.9 Speed

Speed is measured at batch size 1, end to end, on GPU and CPU, at each model's own resolution. It includes CLAHE for C4.

```python
def benchmark(weights, imgsz, device, pre=None, n=100, warmup=10):
    model = YOLO(str(weights)); paths = [s[0] for s in random.Random(0).sample(test_samples, min(n + warmup, len(test_samples)))]
    t = []
    for i, p in enumerate(paths):
        t0 = time.perf_counter(); x = load_inputs([p], pre)[0]; t_pre = (time.perf_counter() - t0) * 1000 if pre else 0.0
        r = model.predict(x, imgsz=imgsz, device=device, verbose=False)[0]
        if i >= warmup:
            t.append(sum(r.speed.values()) + t_pre)
    return float(np.mean(t))

speed_rows = []
models_for_speed = [(label, w, z, None) for label, (w, z) in ZS.items()]
models_for_speed += [(e["name"], RUNS / e["name"] / "weights" / "best.pt", e["imgsz"], pre_of(e["name"])) for e in EXPERIMENTS
                     if (RUNS / e["name"] / "weights" / "best.pt").exists() and not e.get("seed")]
for label, w, z, pre in models_for_speed:
    for dev in (0, "cpu"):
        ms = benchmark(w, z, dev, pre, n=100 if dev == 0 else 30, warmup=10 if dev == 0 else 3)
        speed_rows.append({"label": label, "imgsz": z, "device": "GPU" if dev == 0 else "CPU", "ms_per_frame": round(ms, 2), "FPS": round(1000 / ms, 1)})
speed = pd.DataFrame(speed_rows)
speed.to_csv(OUT / "speed.csv", index=False)
speed
```

---

## Step 7 (Task 2): Figures, error analysis and inference demo

**Figure 1: the configurations at a glance.** This shows mAP50-95 (primary) and AP_small with 95% CIs, for zero-shot and every configuration.

```python
def ci_of(label, metric, ds="UA-DETRAC"):
    if (label, ds) not in RECORDS:
        return (np.nan, np.nan)
    r = [x for x in compare(RECORDS[(label, ds)], RECORDS[(label, ds)], label, label, ds) if x["metric"] == metric][0]
    return (r["B_ci_lo"], r["B_ci_hi"])

main = res[(res.dataset == "UA-DETRAC") & (res.condition == "all")]
order = [l for l in ("E0_yolov8n_zeroshot_640", "C0_default_640", "C1_noaug_640", "C2_cctv_640", "E0_yolov8n_zeroshot_960",
                     "C3_default_960", "C4_clahe_640", "X1_11n_default_640", "X2_1cls_640", "X3_frozen_640") if (main.label == l).any()]
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
for ax, metric in zip(axes, ("mAP50-95", "AP_small")):
    vals = np.array([main[main.label == l][metric].iloc[0] for l in order]); cis = np.array([ci_of(l, metric) for l in order])
    bars = ax.bar(range(len(order)), vals, yerr=np.nan_to_num(np.vstack([vals - cis[:, 0], cis[:, 1] - vals])), capsize=3,
                  color=["#999" if l.startswith("E0") else "#4c72b0" for l in order])
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=6)
    ax.set_xticks(range(len(order)), [l.replace("_zeroshot", " ZS") for l in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(metric); ax.set_title(f"{metric} on the UA-DETRAC test set (95% CI over videos)")
plt.tight_layout(); plt.savefig(OUT / "configs_bar.png", dpi=150); plt.show()
```

**Figure 2: per weather.** This shows mAP50-95 for zero-shot and each configuration, in each weather. Look at rain and night for H2 and H4.

```python
wt = res[(res.dataset == "UA-DETRAC") & res.condition.isin(WEATHER) & res.label.isin(order)]
piv = wt.pivot(index="condition", columns="label", values="mAP50-95").reindex(WEATHER)[order]
ax = piv.plot.bar(figsize=(13, 4), width=0.85, rot=0); ax.set_ylabel("mAP50-95")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))     # outside the axes: never covers a bar
ax.set_title("mAP50-95 per weather condition"); plt.tight_layout(); plt.savefig(OUT / "weather_bar.png", dpi=150); plt.show()
```

**Figure 3: what each vehicle was called, zero-shot vs BEST.** Confusion matrices at confidence ≥ 0.25. Rows are the true class, columns are the predicted class, and "missed" means not found.

```python
if BEST in PAIRS:
    zs_label = zs_of(BEST, 640)
    cols = ["car", "bus", "van", "others", "motorcycle", "missed"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, name in zip(axes, (zs_label, BEST)):
        t = pd.crosstab(PAIRS[name].true, PAIRS[name].pred).reindex(index=DETRAC_NAMES, columns=cols, fill_value=0)
        pct = 100 * t.div(t.sum(axis=1).replace(0, 1), axis=0)
        ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(DETRAC_NAMES)), DETRAC_NAMES)
        for (r, c), v in np.ndenumerate(pct.values):
            ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name, fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "confusion_zeroshot_vs_best.png", dpi=150); plt.show()
```

**Error analysis table:** for each weather and class, how many vehicles were found and correctly named, found but misnamed, or missed, for BEST.

```python
if BEST in PAIRS:
    p = PAIRS[BEST].assign(outcome=lambda d: np.where(d.pred == "missed", "missed", np.where(d.pred == d.true, "correct", "misnamed")))
    err_tab = (pd.crosstab([p.condition, p.true], p.outcome, normalize="index") * 100).round(1)
    err_tab.to_csv(OUT / "error_breakdown.csv"); display(err_tab)
```

**Figure 4: failure gallery.** For BEST, this shows the two test frames with the most errors in each weather. Colour key:
- green: correct;
- red: missed vehicle;
- orange: wrong label (written as "true→predicted");
- magenta: false detection.

Write 2–3 sentences on each pattern you see: tiny distant vehicles, night glare, occlusion, "others" called car, parked vehicles near the ignored regions, and so on.

```python
def failure_gallery(label, per_weather=2, step=40):
    e = EXP[label]; model = YOLO(str(RUNS / label / "weights" / "best.pt")); pre = pre_of(label)
    cand = {w: [] for w in WEATHER}
    for img_p, lbl_p, cond in test_samples[::max(1, step // (56 if SMOKE else 1))]:
        img = cv2.imread(str(img_p)); h, w = img.shape[:2]; seq = seq_of(lbl_p)
        gt, gc = load_gt_cls(lbl_p, w, h); kg = torch.from_numpy(ioa_ignored(gt, seq) <= 0.5); gt, gc = gt[kg], gc[kg]
        r = model.predict(pre(img) if pre else img, imgsz=e["imgsz"], conf=LABEL_CONF, agnostic_nms=True, device=DEVICE, verbose=False)[0]
        pb, pc, ps = r.boxes.xyxy.cpu(), r.boxes.cls.cpu().long(), r.boxes.conf.cpu()
        k = torch.from_numpy(ioa_ignored(pb, seq) <= 0.5); pb, pc, ps = pb[k], pc[k], ps[k]
        o = torch.argsort(ps, descending=True); pb, pc = pb[o], pc[o]
        m = greedy_match(pb, gt); hit = set(m[m >= 0].tolist())
        missed = [g for g in range(len(gt)) if g not in hit]
        wrong = [(d, g) for d, g in enumerate(m) if g >= 0 and int(pc[d]) != int(gc[g])]
        fp = [d for d, g in enumerate(m) if g < 0]
        cand[cond].append((len(missed) + len(wrong) + len(fp), img_p, img, gt, gc, pb, pc, m, missed, wrong, fp))
    picks = [(w, c) for w in WEATHER for c in sorted(cand[w], key=lambda t: -t[0])[:per_weather]]
    fig, axes = plt.subplots(len(picks) // 2 + len(picks) % 2, 2, figsize=(16, 4.6 * ((len(picks) + 1) // 2)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (w, (n_err, img_p, img, gt, gc, pb, pc, m, missed, wrong, fp)) in zip(axes.flat, picks):
        im = img.copy()
        for d, g in enumerate(m):
            if g >= 0 and int(pc[d]) == int(gc[g]):
                cv2.rectangle(im, tuple(pb[d, :2].int().tolist()), tuple(pb[d, 2:].int().tolist()), (0, 200, 0), 1)
        for g in missed:
            cv2.rectangle(im, tuple(gt[g, :2].int().tolist()), tuple(gt[g, 2:].int().tolist()), (0, 0, 255), 2)
        for d, g in wrong:
            cv2.rectangle(im, tuple(pb[d, :2].int().tolist()), tuple(pb[d, 2:].int().tolist()), (0, 140, 255), 2)
            cv2.putText(im, f"{DETRAC_NAMES[int(gc[g])]}->{DETRAC_NAMES[int(pc[d])]}", tuple((pb[d, :2] - torch.tensor([0, 3])).int().tolist()),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)
        for d in fp:
            cv2.rectangle(im, tuple(pb[d, :2].int().tolist()), tuple(pb[d, 2:].int().tolist()), (255, 0, 255), 2)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{w} | {Path(img_p).parent.name}/{Path(img_p).name} | missed {len(missed)}, misnamed {len(wrong)}, false {len(fp)}", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "failure_gallery.png", dpi=110); plt.show()

if BEST:
    failure_gallery(BEST)
```

**Figure 5: qualitative crops on distant vehicles.** This shows ground truth (green), zero-shot YOLOv8n (red) and BEST (blue) on the test frames with the most small vehicles, cropped and enlarged 2×.

```python
def keep_outside_ignored(boxes, lbl):
    return boxes[torch.from_numpy(ioa_ignored(boxes, seq_of(lbl)) <= 0.5)]

def small_only(boxes):
    return boxes[((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) <= SMALL_MAX]

def crop_examples(best_label, n=3, win=(480, 270), zoom=2):
    best_z, pre = EXP[best_label]["imgsz"], pre_of(best_label)
    zs, ft = YOLO("yolov8n.pt"), YOLO(str(RUNS / best_label / "weights" / "best.pt"))
    scored = [(len(small_only(keep_outside_ignored(load_gt(l, 960, 540), l))), p, l, c) for p, l, c in test_samples[::7]]
    picks = sorted(scored, key=lambda t: -t[0])[:n]
    fig, axes = plt.subplots(n, 2, figsize=(14, 4.2 * n), squeeze=False)
    for row, (n_small, p, l, c) in zip(axes, picks):
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        g = keep_outside_ignored(load_gt(l, w, h), l); sg = small_only(g)
        cx, cy = ((sg[:, 0] + sg[:, 2]) / 2).numpy(), ((sg[:, 1] + sg[:, 3]) / 2).numpy()
        best_n, (x0, y0) = -1, (0, 0)
        for wx in range(0, max(w - win[0], 0) + 1, 40):
            for wy in range(0, max(h - win[1], 0) + 1, 30):
                k = int(((cx >= wx) & (cx < wx + win[0]) & (cy >= wy) & (cy < wy + win[1])).sum())
                if k > best_n:
                    best_n, (x0, y0) = k, (wx, wy)
        for ax, (mdl, z, cls, col, title, pp) in zip(row, [(zs, 640, VEHICLE_COCO_IDS, (0, 0, 255), "zero-shot YOLOv8n (red)", None),
                                                          (ft, best_z, None, (255, 120, 0), f"{best_label} (blue)", pre)]):
            im = img.copy()
            r = mdl.predict(pp(img) if pp else img, imgsz=z, conf=0.25, classes=cls, agnostic_nms=True, device=DEVICE, verbose=False)[0]
            for b in g.int().tolist():
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 1)
            for b in keep_outside_ignored(r.boxes.xyxy.cpu(), l).int().tolist():
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), col, 1)
            crop = im[y0:y0 + win[1], x0:x0 + win[0]]
            ax.imshow(cv2.cvtColor(cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB))
            ax.set_title(f"{c} | {best_n} small vehicles in view | {title}", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "qualitative_small.png", dpi=130); plt.show()

if BEST:
    crop_examples(BEST)
    feature_maps(RUNS / BEST / "weights" / "best.pt", "finetuned")   # Task 1 representation: compare with the zero-shot maps
```

**Figure 6: accuracy vs speed.**

```python
gpu = speed[speed.device == "GPU"].set_index("label")["FPS"]
fig, ax = plt.subplots(figsize=(8, 5))
texts = []
for label, m in sorted(zip(main.label, main["mAP50-95"]), key=lambda p: -p[1]):     # top to bottom
    if label in gpu.index:
        ax.scatter(gpu[label], m, s=60, marker="o" if label.startswith("E0") else "s")
        texts.append(ax.annotate(label.replace("_zeroshot", " ZS"), (gpu[label], m), fontsize=7,
                                 xytext=(5, 3), textcoords="offset points"))
ax.axvline(25, ls="--", c="grey", lw=1); ax.text(26, ax.get_ylim()[0], "25 fps (CCTV)", fontsize=8, color="grey")
ax.set_xlabel("FPS (GPU, batch 1)"); ax.set_ylabel("mAP50-95 (UA-DETRAC test)"); ax.set_title("Accuracy vs speed")
plt.tight_layout(); fig.canvas.draw()   # final layout first, then fix overlapping labels
for i, t in enumerate(texts):           # push a label down until it no longer overlaps one placed above it
    for _ in range(20):
        if not any(t.get_window_extent().overlaps(u.get_window_extent()) for u in texts[:i]):
            break
        x, y = t.get_position(); t.set_position((x, y - 9))
plt.savefig(OUT / "accuracy_vs_fps.png", dpi=150); plt.show()
```

### 7.1 Inference demonstration (required by the brief)

This runs the final model on **previously unseen** images:
- one frame from each weather in the **test** videos, which were never used for training or for any choice;
- optionally, your own traffic photo (`DEMO_IMAGE`), which the model has never seen and which comes from a different camera and city.

It prints every detection (class, confidence, box) and the time taken.

For the submission, set `DEMO_WEIGHTS_URL` to the *direct-download* link of your shared `best.pt` (Step 11). The cell then downloads the weights, so it runs on a marker's machine without your `runs/` folder.

**Live video demo:** `python live_demo.py` plays unseen test videos (default `MVI_39311` sunny, then `MVI_40761` night) with zero-shot YOLOv8n and the fine-tuned BEST side by side, live on the GPU, showing boxes, vehicles per class and ms per frame. `--ignored` shades the regions UA-DETRAC does not score; `--save demo.mp4 --no-window` records a backup video. Keys: space = pause, n = next video, q = quit.

```python
DEMO_WEIGHTS_URL = ""        # e.g. a GitHub release or Hugging Face "resolve" link to best.pt (direct download)
DEMO_IMAGE = ""              # optional path to your own traffic photo

demo_label = BEST
demo_w = RUNS / demo_label / "weights" / "best.pt"
if DEMO_WEIGHTS_URL:
    demo_w = PROJECT / "weights" / "demo_best.pt"; demo_w.parent.mkdir(exist_ok=True)
    if not demo_w.exists():
        torch.hub.download_url_to_file(DEMO_WEIGHTS_URL, str(demo_w))
demo_model, demo_z, demo_pre = YOLO(str(demo_w)), EXP[demo_label]["imgsz"], pre_of(demo_label)

rng = random.Random(1)
demo_imgs = [rng.choice([s for s in test_samples if s[2] == w])[0] for w in WEATHER if any(s[2] == w for s in test_samples)]
if DEMO_IMAGE:
    demo_imgs.append(Path(DEMO_IMAGE))
fig, axes = plt.subplots((len(demo_imgs) + 1) // 2, 2, figsize=(16, 4.8 * ((len(demo_imgs) + 1) // 2)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, p in zip(axes.flat, demo_imgs):
    img = cv2.imread(str(p))
    t0 = time.perf_counter()
    r = demo_model.predict(demo_pre(img) if demo_pre else img, imgsz=demo_z, conf=0.25, device=DEVICE, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    dets = pd.DataFrame({"class": [r.names[int(c)] for c in r.boxes.cls], "conf": r.boxes.conf.cpu().numpy().round(2),
                         **dict(zip(["x1", "y1", "x2", "y2"], r.boxes.xyxy.cpu().numpy().round(0).T))})
    print(f"{p.parent.name}/{p.name}: {len(dets)} vehicles in {ms:.1f} ms | {dict(Counter(dets['class']))}")
    ax.imshow(cv2.cvtColor(r.plot(img=img.copy(), line_width=1, font_size=8), cv2.COLOR_BGR2RGB)); ax.set_title(f"{p.parent.name}/{p.name} ({ms:.0f} ms)", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "inference_demo.png", dpi=110); plt.show()
dets.head(10)
```

---

## Step 8: Fill in the report tables

Pull the numbers straight from the CSVs. Never retype them from plots.

**Table 1, dataset** (from `dataset_stats_by_video.csv` and `converted.json`): videos, frames and boxes per class for train, validation and test, plus small-box and occlusion shares.

**Table 2, configurations** (Task 1): ID, factor changed, exact settings. Copy the settings from `results/finetune/configs/*.yaml`, Step 11.

**Table 3, training settings** (Task 2): the table in Step 5.2, plus the epochs actually run and the best epoch from `training_summary.csv`.

**Table 4, main results, boxes** (the experiment table the brief asks for):

| Model | mAP50-95 [95% CI] | mAP50 | mAP75 | AP_small [95% CI] | recall@300 | Δ mAP50-95 vs C0 [95% CI] |
|---|---|---:|---:|---|---:|---|
| R0 zero-shot 640 | | | | | | |
| C0 baseline (seed 0; mean ± sd of 3 seeds in a footnote) | | | | | | — |
| C1 no augmentation | | | | | | |
| C2 CCTV augmentation | | | | | | |
| C3 960 px | | | | | | |
| C4 CLAHE (optional) | | | | | | |

**Table 5, labels** (`label_results.csv`, `label_accuracy.csv`, `label_comparisons.csv`): AP50-95 for car, bus, van and others; balanced accuracy; "others" accuracy; and Δ against zero-shot (3-class) and against C0 (4-class), with CIs.

**Table 6, per weather** (`comparisons_by_weather.csv`): Δ mAP50-95 and Δ AP_small of C2, C3 and C4 against C0, in each weather. Per-weather CIs are wide (8–12 videos each).

**Table 7, speed** (`speed.csv`): FPS on GPU and CPU. Mark which configurations stay above 25 FPS.

**Table 8 (optional), forgetting** (`forgetting_coco.csv`): COCO-vehicle mAP50-95, zero-shot vs C0 (and X3).

**Reading significance:**
- A difference is real only when its 95% CI excludes 0 **and** it is larger than the C0 seed spread (`seed_spread.csv`).
- Write it with the interval, e.g. "+0.05 [0.03, 0.07]", never just "improved".
- With 40 test videos, AP_small differences under about 0.02 are usually not resolvable.

---

## Step 9: Report structure (follows the brief's marking)

1. **Introduction:**
   - the application: vehicle detection in traffic CCTV, with counting, queue lengths and heavy-vehicle shares as uses;
   - why it is hard: small distant vehicles, night, rain, occlusion;
   - the research question and H1–H4.
2. **Dataset and justification** (Task 1):
   - Why UA-DETRAC: real fixed CCTV, 4 vehicle types, weather labels, an official train/test split, ignored-region annotations, and widely used.
   - Its characteristics, annotation format and class distribution (Table 1, including the 43 "others" vehicles).
   - Its quality issues (Step 3.2).
   - The split, and the anti-leakage rules (videos, sites, the test set used once).
3. **Data processing pipeline** (Task 1): the 9-step table in Step 4.1, the label-check and processing-preview figures, and why each step exists.
4. **Preprocessing, augmentation and representation** (Task 1):
   - the configurations (Table 2), with the reasoning behind each CCTV transform and why vertical flips are excluded;
   - the CLAHE figure;
   - raw pixels vs handcrafted vs deep features, with the feature-map figures;
   - the augmented-batch figure.
5. **Model and training** (Task 2):
   - the YOLOv8n architecture and why it was chosen;
   - the loss terms;
   - transfer learning;
   - Table 3;
   - the evaluation protocol: identical for every model, BEST chosen on validation only, and the paired video bootstrap plus seed spread.
6. **Results** (Task 2): Tables 4–7 and Figures 1–3 and 6, with one paragraph per hypothesis quoting Δ with CIs and comparing it with the seed spread.
7. **Error analysis** (Task 2): the error-breakdown table, the failure gallery and the qualitative crops. Name the patterns and explain them.
8. **Inference demonstration** (Task 2): the demo figure, the printed detections and timings, and the external photo if you used one.
9. **Task 3:**
   - **A:** calibration results (K, distortion, reprojection error), the bird's-eye view, and the filtering, FFT, gradient and keypoint figures, with short explanations.
   - **B:** optical flow, its visualisation and the motion statistics.
10. **Tools and techniques:**
    - the versions from Step 2: Python, PyTorch, Ultralytics, torchmetrics/pycocotools, OpenCV, Albumentations;
    - the hardware;
    - which parts are your own implementation: the conversion, split, evaluation protocol, bootstrap, label metrics, CLAHE pipeline and experiments. The pretrained model and the training loop are Ultralytics'.
11. **Critical discussion and limitations:**
    - which data-processing factor mattered most, and why;
    - whether the gains landed where expected (rain/night);
    - the label results and the 43-vehicle limit on "others";
    - forgetting (#10038, and Table 8 if run);
    - **limitations:**
      - one seed per configuration except C0
      - a single dataset from two Chinese cities
      - laptop timings
      - label accuracy depends on the 0.25 cut-off
      - the CCTV augmentation strengths were set by reasoning, not tuned
12. **Conclusion:** the best configuration (chosen on validation), its gains over zero-shot with CIs, and its FPS.
13. **How to run:** the notebooks in order, the `FT_SMOKE=1` smoke test, the expected runtime, and the weight links.
14. **References:** UA-DETRAC (Wen et al., CVIU 2020), the model references [1]–[11] listed in Step 5.1 (YOLOv8, YOLO11, their architecture reviews and components), COCO (Lin et al., ECCV 2014), CLAHE (Zuiderveld, 1994), Albumentations (Buslaev et al., 2020), Yosinski et al. (NeurIPS 2014) on transferability, Ultralytics issue #10038 and the papers it cites on forgetting (Kirkpatrick et al., PNAS 2017; Li & Hoiem, ECCV 2016), and OpenCV.

**Contribution statements** (what is yours, said plainly):
1. A **fair zero-shot benchmark** of compact YOLO models on UA-DETRAC, which corrects a common masking flaw that understated mAP50 by about 11 points.
2. A **controlled, one-factor-at-a-time study of data processing**: no, default and CCTV-tailored augmentation; 640 vs 960 px input; optionally CLAHE. It is measured on both boxes and labels, with video-bootstrap CIs and a 3-seed noise floor, and every decision is taken off the test set.
3. **Label-space adaptation:** vans become nameable, and the "others" gain is quantified. The analysis shows that the "others" accuracy is limited by data (43 training vehicles), not by the method.
4. *(Optional)* A measured **specialisation-vs-generalisation** check on COCO vehicles, answering the forgetting question of issue #10038.

---

## Step 10 (Task 3): Classical computer vision and optical flow

Create a second notebook, `task3_classical_cv.ipynb`. It needs only OpenCV, NumPy and Matplotlib, runs on the CPU in a few minutes, and writes its figures to `results/task3/`. It uses UA-DETRAC frames, so it connects to the main project, but it does not depend on it.

```python
import json, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, cv2, matplotlib.pyplot as plt

PROJECT = Path.cwd()
IMG_ROOT = next((PROJECT / "data" / "ua-detrac" / "DETRAC-Images").rglob("MVI_40141")).parent
T3 = PROJECT / "results" / "task3"; T3.mkdir(parents=True, exist_ok=True)
FRAME = cv2.imread(str(IMG_ROOT / "MVI_40141" / "img00001.jpg"))      # stable camera, daytime, wet road
GRAY = cv2.cvtColor(FRAME, cv2.COLOR_BGR2GRAY)
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
print(FRAME.shape, cv2.__version__)
```

### 10.1 Experiment A1: camera calibration

The cell uses your own photos of a printed checkerboard if `data/calib/*.jpg` exists. That is preferred: take about 15 phone photos from different angles. Otherwise it downloads OpenCV's 13 sample chessboard images (`left01–14.jpg`; there is no `left10.jpg`).
- **Method:** Zhang's method in `cv2.calibrateCamera`.
- **Outputs:**
  - the camera matrix K (focal lengths and principal point);
  - the distortion coefficients (k1, k2, p1, p2, k3);
  - the **RMS reprojection error**: under about 0.5 px is good;
  - an undistorted image, in which straight lines become straight.

```python
CALIB = PROJECT / "data" / "calib"
PATTERN = (9, 6)                        # inner corners per row and column of the checkerboard
SQUARE = 1.0                            # square size (any unit; set your printed size in mm to get K in those units)
if not list(CALIB.glob("*.jpg")):
    CALIB.mkdir(parents=True, exist_ok=True)
    for i in (*range(1, 10), *range(11, 15)):          # OpenCV's sample set has no left10.jpg
        url = f"https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/left{i:02d}.jpg"
        try:
            urllib.request.urlretrieve(url, CALIB / f"left{i:02d}.jpg")
        except Exception as e:
            print("skip", url, e)

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
obj_pts, img_pts, used = [], [], []
for p in sorted(CALIB.glob("*.jpg")):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    ok, corners = cv2.findChessboardCorners(g, PATTERN)
    if ok:
        corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj_pts.append(objp); img_pts.append(corners); used.append(p)
print(f"checkerboard found in {len(used)} of {len(list(CALIB.glob('*.jpg')))} images")
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, g.shape[::-1], None, None)
per_img = [float(np.sqrt(np.mean(np.sum((ip.reshape(-1, 2) - cv2.projectPoints(op, rv, tv, K, dist)[0].reshape(-1, 2)) ** 2, 1))))
           for op, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs)]          # RMS error per image, in pixels
print("RMS reprojection error:", round(rms, 3), "px\nK =\n", K.round(1), "\ndistortion (k1 k2 p1 p2 k3):", dist.ravel().round(4))
json.dump({"rms_px": rms, "K": K.tolist(), "dist": dist.ravel().tolist(), "per_image_px": per_img, "images": [p.name for p in used]},
          open(T3 / "calibration.json", "w"), indent=1)

img = cv2.imread(str(used[0])); h, w = img.shape[:2]
newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
und = cv2.undistort(img, K, dist, None, newK)
vis = cv2.drawChessboardCorners(img.copy(), PATTERN, img_pts[0], True)
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].imshow(rgb(vis)); ax[0].set_title("detected corners")
ax[1].imshow(rgb(und)); ax[1].set_title("undistorted")
ax[2].bar(range(len(per_img)), per_img); ax[2].set_title("reprojection error per image (px)")
for a in ax[:2]:
    a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A1_calibration.png", dpi=110); plt.show()
```

### 10.2 Experiment A2: geometric correction (bird's-eye view with a homography)

A **homography** maps one plane onto another. The road is approximately a plane, so 4 points on the road surface in the CCTV image, mapped to a rectangle, give a top-down view in which distances along the road become roughly uniform. That is the basis of speed estimation from fixed cameras.

The 4 points below mark the right-hand carriageway of MVI_40141: the central barrier on the left and the kerb on the right, at two distances. If you choose another frame, read new points off the image (with a plotting tool, or by trial and error) and check that the lane markings come out parallel.

```python
SRC = np.float32([[503, 200], [678, 200], [942, 400], [510, 400]])   # top-left, top-right, bottom-right, bottom-left
W_OUT, H_OUT = 300, 600
DST = np.float32([[0, 0], [W_OUT, 0], [W_OUT, H_OUT], [0, H_OUT]])
Hm = cv2.getPerspectiveTransform(SRC, DST)
bird = cv2.warpPerspective(FRAME, Hm, (W_OUT, H_OUT))
vis = FRAME.copy(); cv2.polylines(vis, [SRC.astype(int)], True, (0, 255, 255), 2)
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
ax[0].imshow(rgb(vis)); ax[0].set_title("CCTV view with the road quadrilateral")
ax[1].imshow(rgb(bird)); ax[1].set_title("bird's-eye view (homography)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A2_homography.png", dpi=110); plt.show()
print("H =\n", Hm.round(4))
```

### 10.3 Experiment A3: linear filtering (and why it matters for CCTV)

Gaussian noise (σ = 20) is added to the frame, then removed with box, Gaussian, median and bilateral filters. Each result is scored with PSNR against the clean frame. An unsharp mask shows the opposite operation, sharpening.

```python
def psnr(a, b):
    return cv2.PSNR(a, b)
noisy = np.clip(FRAME.astype(np.float32) + np.random.default_rng(0).normal(0, 20, FRAME.shape), 0, 255).astype(np.uint8)
filters = {"box 5x5": cv2.blur(noisy, (5, 5)), "Gaussian 5x5, s=1.5": cv2.GaussianBlur(noisy, (5, 5), 1.5),
           "median 5": cv2.medianBlur(noisy, 5), "bilateral": cv2.bilateralFilter(noisy, 9, 50, 50)}
sharp = cv2.addWeighted(FRAME, 1.5, cv2.GaussianBlur(FRAME, (0, 0), 3), -0.5, 0)   # unsharp mask
panels = [("noisy (PSNR %.1f dB)" % psnr(FRAME, noisy), noisy)] + [(f"{k} ({psnr(FRAME, v):.1f} dB)", v) for k, v in filters.items()] + [("unsharp mask (sharpening)", sharp)]
fig, axes = plt.subplots(2, 3, figsize=(16, 6))
for a, (t, im) in zip(axes.flat, panels):
    a.imshow(rgb(im[150:420, 300:780])); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A3_filtering.png", dpi=110); plt.show()
```

### 10.4 Experiment A4: frequency-domain processing

The 2-D FFT of the grey frame is computed and shown with the low frequencies centred. Two masks are applied:
- a Gaussian **low-pass**, which keeps the smooth shading and blurs the image;
- the matching **high-pass**, which keeps edges and fine texture: lane markings and vehicle outlines.

```python
F = np.fft.fftshift(np.fft.fft2(GRAY.astype(np.float32)))
h, w = GRAY.shape; yy, xx = np.mgrid[:h, :w]
D2 = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
lowpass = np.exp(-D2 / (2 * 30.0 ** 2))
back = lambda M: np.real(np.fft.ifft2(np.fft.ifftshift(F * M)))
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
ax[0].imshow(GRAY, cmap="gray"); ax[0].set_title("input")
ax[1].imshow(np.log1p(np.abs(F)), cmap="magma"); ax[1].set_title("log |FFT| (centred)")
ax[2].imshow(back(lowpass), cmap="gray"); ax[2].set_title("Gaussian low-pass (sigma=30)")
ax[3].imshow(np.abs(back(1 - lowpass)), cmap="gray", vmax=60); ax[3].set_title("high-pass (1 - low-pass)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A4_frequency.png", dpi=110); plt.show()
```

### 10.5 Experiment A5: image gradients and edges

- **Sobel** derivatives in x and y, the gradient magnitude, and the orientation (shown as colour, weighted by magnitude).
- **Laplacian.**
- **Canny** edges.

Vertical lane markings respond in Gx and horizontal vehicle edges in Gy. That is the kind of low-level structure the first CNN layers learn by themselves (compare with the Task 1 feature maps).

```python
g = cv2.GaussianBlur(GRAY, (3, 3), 0)
gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
hsv = np.zeros((*g.shape, 3), np.uint8); hsv[..., 0] = (ang / 2).astype(np.uint8); hsv[..., 1] = 255
hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
panels = [("Sobel Gx", np.abs(gx)), ("Sobel Gy", np.abs(gy)), ("gradient magnitude", mag),
          ("orientation (colour) x magnitude", cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)),
          ("Laplacian", np.abs(cv2.Laplacian(g, cv2.CV_32F))), ("Canny (50, 150)", cv2.Canny(g, 50, 150))]
fig, axes = plt.subplots(2, 3, figsize=(16, 6))
for a, (t, im) in zip(axes.flat, panels):
    a.imshow(im, cmap=None if im.ndim == 3 else "gray", vmax=None if im.ndim == 3 or im.dtype == np.uint8 else np.percentile(im, 99))
    a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A5_gradients.png", dpi=110); plt.show()
```

### 10.6 Experiment A6: interest points

- **Harris corners**, **Shi-Tomasi** "good features to track", and **ORB** and **SIFT** keypoints with their scale.
- **ORB matching** between this frame and the frame 1 second later, with ratio test and RANSAC homography. Points on the static road and buildings match consistently. Points on moving vehicles are rejected as outliers.

```python
harris = cv2.cornerHarris(np.float32(GRAY), 2, 3, 0.04)
vis_h = FRAME.copy(); vis_h[harris > 0.01 * harris.max()] = (0, 0, 255)
st = cv2.goodFeaturesToTrack(GRAY, 300, 0.01, 8)
vis_s = FRAME.copy()
for x, y in st.reshape(-1, 2).astype(int):
    cv2.circle(vis_s, (x, y), 3, (0, 255, 0), -1)
orb = cv2.ORB_create(1000); kp_o, des_o = orb.detectAndCompute(GRAY, None)
sift = cv2.SIFT_create(500); kp_s = sift.detect(GRAY, None)
flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for a, (t, im) in zip(axes.flat, [("Harris corners (red)", vis_h), (f"Shi-Tomasi: {len(st)} points", vis_s),
                                  (f"ORB: {len(kp_o)} keypoints ({min(300, len(kp_o))} drawn)", cv2.drawKeypoints(FRAME, kp_o[:300], None, (255, 0, 0), flags)),
                                  (f"SIFT: {len(kp_s)} keypoints (size = scale)", cv2.drawKeypoints(FRAME, kp_s, None, (0, 200, 255), flags))]):
    a.imshow(rgb(im)); a.set_title(t, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "A6_keypoints.png", dpi=100); plt.show()

later = cv2.imread(str(IMG_ROOT / "MVI_40141" / "img00026.jpg"), cv2.IMREAD_GRAYSCALE)     # 1 second later
kp2, des2 = orb.detectAndCompute(later, None)
good = [m for m, n in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_o, des2, k=2) if m.distance < 0.75 * n.distance]
src = np.float32([kp_o[m.queryIdx].pt for m in good]); dst = np.float32([kp2[m.trainIdx].pt for m in good])
Hh, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
print(f"{len(good)} ORB matches after the ratio test, {int(inl.sum())} RANSAC inliers (static scene)")
vis_m = cv2.drawMatches(GRAY, kp_o, later, kp2, [m for m, k in zip(good, inl.ravel()) if k][:80], None,
                        matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
plt.figure(figsize=(16, 5)); plt.imshow(rgb(vis_m)); plt.axis("off"); plt.title("ORB inlier matches, frame 1 vs frame 26")
plt.tight_layout(); plt.savefig(T3 / "A6_orb_matches.png", dpi=100); plt.show()
```

### 10.7 Experiment B: dense optical flow between two consecutive frames (Option 1)

**Farnebäck's method** fits a quadratic polynomial to each pixel neighbourhood in both frames and solves for the displacement. That gives one motion vector **per pixel**.

Because the camera is fixed (MVI_40141 is marked "stable"), the background should show nearly zero motion, so the moving vehicles stand out.

The cell shows:
- the flow as colour (hue = direction, brightness = speed);
- sparse arrows;
- a moving-pixel mask.

It also gives a simple quantitative check: the average flow magnitude **inside** the annotated vehicle boxes compared with the background.

```python
f1 = cv2.imread(str(IMG_ROOT / "MVI_40141" / "img00001.jpg")); f2 = cv2.imread(str(IMG_ROOT / "MVI_40141" / "img00002.jpg"))
g1, g2 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
flow = cv2.calcOpticalFlowFarneback(g1, g2, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
hsv = np.zeros_like(f1); hsv[..., 0] = (ang / 2).astype(np.uint8); hsv[..., 1] = 255
hsv[..., 2] = np.clip(mag / np.percentile(mag, 99.5) * 255, 0, 255).astype(np.uint8)
moving = (mag > 1.0).astype(np.uint8) * 255

# vehicle boxes of frame 1 from the training annotation, to check where the motion is
xml = next((PROJECT / "data" / "ua-detrac" / "DETRAC-Train-Annotations-XML").rglob("MVI_40141.xml"))
fr = next(f for f in ET.parse(xml).getroot().iter("frame") if f.get("num") == "1")
boxes = [[float(b.get(k)) for k in ("left", "top", "width", "height")] for b in fr.iter("box")]
inside = np.zeros(g1.shape, bool)
for l, t, bw, bh in boxes:
    inside[int(t):int(t + bh), int(l):int(l + bw)] = True
print(f"mean flow inside {len(boxes)} vehicle boxes: {mag[inside].mean():.2f} px/frame | background: {mag[~inside].mean():.2f} px/frame")

arrows = f1.copy()
for y in range(8, g1.shape[0], 16):
    for x in range(8, g1.shape[1], 16):
        dx, dy = flow[y, x]
        if np.hypot(dx, dy) > 1.0:
            cv2.arrowedLine(arrows, (x, y), (int(x + 4 * dx), int(y + 4 * dy)), (0, 255, 255), 1, tipLength=0.4)
for l, t, bw, bh in boxes:
    cv2.rectangle(arrows, (int(l), int(t)), (int(l + bw), int(t + bh)), (0, 255, 0), 1)
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for a, (t, im) in zip(axes.flat, [("frame t", rgb(f1)), ("flow (hue = direction, brightness = speed)", cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)),
                                  ("flow arrows (x4) and annotated vehicles", rgb(arrows)), ("moving pixels (|flow| > 1 px)", moving)]):
    a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(t, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(T3 / "B_optical_flow.png", dpi=100); plt.show()
```

What to write in the report:
- the vehicles light up and the road stays dark;
- nearer vehicles move more pixels per frame than distant ones, because of perspective;
- textureless regions (sky, the wet road) give unreliable flow, which is the aperture problem;
- the flow can be combined with the A2 homography to estimate speeds in m/s, which you can mention as an extension.

---

## Step 11: Submission package (ZIP ≤ 5 MB, weights as links)

The ZIP must contain only **code and configuration**. Images, datasets and weights do not fit in 5 MB.
- **Weights:** upload each `best.pt` you report (about 6 MB each) somewhere public and put the links in the report and the README.
  - Options: a GitHub release, Hugging Face, or Google Drive with "anyone with the link".
  - Test every link in a logged-out browser window.
- **Notebooks:** they go into the ZIP **without outputs**, which keeps the size small. The report and `results/` already hold the figures.

```python
SUB = PROJECT / "submission"; SUB.mkdir(exist_ok=True)
CFG_DIR = OUT / "configs"; CFG_DIR.mkdir(exist_ok=True)
for e in EXPERIMENTS:                                   # exact training settings of every run, as Ultralytics recorded them
    a = RUNS / e["name"] / "args.yaml"
    if a.exists():
        shutil.copy(a, CFG_DIR / f"{e['name']}.yaml")
SHARE = OUT / "weights_to_share"; SHARE.mkdir(exist_ok=True)
for e in EXPERIMENTS:
    b = RUNS / e["name"] / "weights" / "best.pt"
    if b.exists() and not e.get("seed"):
        shutil.copy(b, SHARE / f"{e['name']}_best.pt")
print("upload these and paste the links into README.md / the report:", sorted(p.name for p in SHARE.glob("*.pt")))

readme = SUB / "README.md"
if not readme.exists():
    readme.write_text("# FCVG101 coursework - vehicle detection on UA-DETRAC\n\n"
                      "Run order: prepare_test_set.ipynb -> finetune_yolo_uadetrac.ipynb -> task3_classical_cv.ipynb\n"
                      "Smoke test first: set FT_SMOKE=1 before starting Jupyter.\n\nTrained weights (links):\n- C0: <link>\n- BEST: <link>\n")

def strip_outputs(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return json.dumps(nb, indent=1)

zip_path = SUB / "submission_code.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for nb in ("prepare_test_set.ipynb", "zero_shot_baseline.ipynb", "finetune_yolo_uadetrac.ipynb", "task3_classical_cv.ipynb"):
        if (PROJECT / nb).exists():
            z.writestr(nb, strip_outputs(PROJECT / nb))
    if (PROJECT / "architecture_figures.py").exists():               # the script that draws the model figures
        z.write(PROJECT / "architecture_figures.py", "architecture_figures.py")
    for f in sorted(CFG_DIR.glob("*.yaml")):
        z.write(f, f"configs/{f.name}")
    z.write(TRAIN_DIR / "split.json", "configs/split.json")
    z.write(readme, "README.md")
    for f in sorted(OUT.glob("*.csv")):
        z.write(f, f"results/{f.name}")
size = zip_path.stat().st_size / 1e6
print(f"{zip_path}: {size:.2f} MB"); assert size < 5, "ZIP over 5 MB - remove large files"
```

---

## Step 12: Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CUDA out of memory` | batch too large for 8 GB at this resolution | halve `BATCH[imgsz]` for that run; close other GPU apps |
| Data loader crash, `BrokenPipeError`, `spawn` errors | Windows multiprocessing in Jupyter | `WORKERS = 0` |
| `C2 needs albumentations` | the package is not installed | run the `%pip` cell in Step 2, then restart the kernel |
| C2 log shows no `albumentations:` line, or a parameter error | different Albumentations version | check the transform arguments against your installed version's docs; keep the same intent |
| Training slow, GPU utilisation low | on battery, or data loading is the bottleneck | plug in; Best-performance mode; `WORKERS = 4–8`; or `cache="disk"` in `train_args` |
| `Transferred 3xx/3yy items` | normal: the new 4-class head cannot be copied from COCO | nothing |
| Validation mAP flat at 0 | labels empty or in the wrong format | rerun the label check; a `.txt` line is `class cx cy w h`, class 0–3, normalised 0–1 |
| `... was converted with other classes` | `work/detrac_train_yolo` comes from an older guide version | delete it (and `split.json` with it) and rerun Steps 3.3–4 |
| Log says "`optimizer=auto` ... ignoring `lr0`" | the explicit optimizer did not reach `model.train` | check that `optimizer=OPTIMIZER` is passed |
| C4 much worse than C0 on test | CLAHE was not applied to the test frames | the predictor must use `pre_of("C4_clahe_640")`; check `load_inputs` |
| `AssertionError: ... vs torchmetrics` | records and metrics disagree | do not trust the CIs; check that the same samples were used |
| Two runs of the same configuration differ slightly | GPU training is not bit-exact | expected; this is why C0 has 3 seeds |
| Disk filling up | many checkpoints and the CLAHE copy | keep `best.pt` and `last.pt`; the CLAHE copy (~1.5 GB) can be deleted after C4 |

---

## Step 13: Final checklist and timeline

**Checklist**
- [ ] `FT_SMOKE=1` run completed end to end before the real run
- [ ] Split: whole videos and whole sites; visual check done; no test video in `split.json`
- [ ] Label check looked right: tight boxes, black ignored regions, correct class names
- [ ] Training logs show `SGD` with `lr0=0.01`, and the intended `albumentations:` line for each configuration
- [ ] `DONE` exists for every run you report
- [ ] "bootstrap AP matches torchmetrics" printed
- [ ] `BEST` chosen by **validation** mAP50-95, never by a test score
- [ ] Every claimed improvement has a CI that excludes 0 **and** is larger than the seed spread
- [ ] Labels reported (including van), per-weather results, error analysis, inference demo
- [ ] Task 3 A and B figures produced, with explanations
- [ ] ZIP under 5 MB, weights uploaded, links tested while logged out, README run instructions complete

**Suggested timeline**

| Day | Work |
|---|---|
| 1 | Steps 1–4: environment, statistics, split and its visual check, conversion, label check, preview figures; smoke run |
| 1 (overnight) | C0 and C1 |
| 2 | Task 3 notebook (Step 10, about 8 h of your time); start C2 overnight |
| 3 | C3 (960) overnight; draft report sections 1–4 |
| 4 | C0 seeds 1 and 2 overnight; optional C4, X1–X3 if time allows |
| 5 | Step 6 evaluation (2–4 h of GPU), Step 7 figures, error analysis, inference demo |
| 6–7 | Report sections 5–13, tables from the CSVs, the submission package (Step 11) |

If you only reach the end of day 3, you already have the baseline, three Task 1 configurations, the comparison with zero-shot, all of Task 3, and enough material for every section the brief requires.
