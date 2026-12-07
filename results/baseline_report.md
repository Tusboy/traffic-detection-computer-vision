# Zero-Shot Baseline Report: YOLOv8n / YOLO11n on Traffic CCTV (fair protocol)

**Setup.** COCO-pretrained YOLOv8n and YOLO11n, with no training, on the **40 official UA-DETRAC test sequences**. Every 10th frame is used: 5,625 frames, roadside cameras in Beijing, tagged sunny / cloudy / rainy / night.

**Two outputs are evaluated separately:**
1. **Bounding boxes (localization).** Is each vehicle found and boxed tightly? This is class-agnostic: car, motorcycle, bus and truck are merged into one "vehicle" class.
2. **Class labels (classification).** Is each vehicle called the right type? UA-DETRAC classes are mapped to COCO as car → car, bus → bus, others → truck. Van has no COCO class and is not scored.

**Protocol.**
- Raw, unaltered frames. Predictions and ground truth with more than 50% of their area inside an ignored region are dropped after inference, as in the official UA-DETRAC evaluation.
- Confidence 0.001, NMS IoU 0.7, max 300 detections, 640 px, torchmetrics/pycocotools.
- 95% CIs come from 1,000 bootstrap resamples of whole videos, stratified by weather, seed 0. Model differences use paired resamples.
- Hardware: RTX 4060 Laptop GPU, PyTorch 2.14.1+cu126, Ultralytics 8.4.174.

## Table 1: Evaluation data

| Condition | Videos | Frames | Boxes | Boxes/frame | Small (<32²) | GT in ignored regions |
|---|---:|---:|---:|---:|---:|---:|
| sunny | 8 | 1,199 | 8,240 | 6.9 | 754 (9.2%) | 815 |
| cloudy | 11 | 1,283 | 21,149 | 16.5 | 1,707 (8.1%) | 1,698 |
| rainy | 9 | 1,292 | 22,032 | 17.1 | 1,963 (8.9%) | 1,677 |
| night | 12 | 1,851 | 16,980 | 9.2 | 370 (2.2%) | 1,268 |
| **all** | **40** | **5,625** | **68,401** | 12.2 | 4,794 (7.0%) | 5,458 |

Box and small-box counts are before filtering: they include the 5,458 boxes in ignored regions, so 62,943 boxes are actually scored. Ground-truth classes are mostly cars, then buses, vans and "others" (trucks and other large vehicles). Table 2b gives the counts that the label evaluation uses.

## Table 2: Bounding boxes, zero-shot (headline, 95% bootstrap CI)

**How to read the metrics** (all range from 0 to 1; higher is better):
- **IoU (Intersection over Union):** how much a predicted box overlaps the true box. 1 is a perfect match; 0.5 means roughly half overlap. A prediction counts as correct only if its IoU with an unmatched true box reaches the threshold.
- **mAP50:** average precision with a lenient threshold (IoU ≥ 0.5). It summarises the whole precision–recall trade-off: how many vehicles are found, and how many detections are correct. It answers "did the model find the vehicle roughly in the right place?"
- **mAP75:** the same, but a box must overlap at least 75%, i.e. fit tightly.
- **mAP50-95:** the same score averaged over ten thresholds from IoU 0.50 to 0.95. It rewards tight, accurate boxes, so it is always lower than mAP50. The gap between the two shows how imprecise the boxes are.
- **AP_small:** mAP50-95 computed only on small vehicles (smaller than 32×32 pixels, e.g. distant cars). It isolates how well the model handles far-away objects.
- **recall@300:** the share of true vehicles the model finds when allowed up to 300 detections per image, averaged over the same ten IoU thresholds. 0.69 means that, on average, 31% of vehicles are missed or boxed too loosely.
- **95% CI (confidence interval):** the range the score would likely fall in if the test were repeated on other similar videos. It comes from 1,000 bootstrap resamples of whole videos. Narrow means reliable; wide means few videos behind the number.
- **Gap and difference rows:** a gap (e.g. rainy − sunny) or a model difference is real only if its CI excludes 0. Bold marks those cases. If the CI crosses 0, the difference may be chance.
- **all vs macro:** *all* pools every vehicle box from every frame, so conditions with more boxes weigh more (rainy holds 32% of the scored boxes, night 25%). *macro* averages the four weather scores equally.

| Condition | v8n mAP50 [95% CI] | v8n mAP50-95 | 11n mAP50 [95% CI] | 11n mAP50-95 | 11n AP_small | 11n recall@300 |
|---|---|---:|---|---:|---:|---:|
| Sunny | 0.927 [0.887, 0.965] | 0.634 | 0.929 [0.890, 0.966] | 0.639 | 0.262 | 0.709 |
| Cloudy | 0.887 [0.841, 0.935] | 0.613 | 0.894 [0.846, 0.940] | 0.620 | 0.300 | 0.704 |
| Rainy | 0.829 [0.786, 0.885] | 0.560 | 0.831 [0.779, 0.902] | 0.571 | 0.172 | 0.659 |
| Night | 0.899 [0.830, 0.952] | 0.617 | 0.903 [0.839, 0.954] | 0.627 | 0.079 | 0.713 |
| **All** (pooled) | **0.875** [0.846, 0.905] | **0.598** | **0.880** [0.849, 0.912] | **0.607** | 0.226 | 0.692 |
| **Macro** (4 conditions) | **0.886** [0.862, 0.912] | 0.606 | **0.889** [0.865, 0.918] | 0.614 | 0.203 | 0.696 |
| Rainy − sunny (mAP50) | **−0.097** [−0.166, −0.029] | | **−0.098** [−0.175, −0.017] | | | |
| Night − sunny (mAP50) | −0.028 [−0.111, 0.038] | | −0.026 [−0.104, 0.038] | | | |
| YOLO11n − YOLOv8n, all | | | +0.005 [−0.002, 0.011] | **+0.009** [0.004, 0.014] | | |

**Box tightness and size (all frames, v8n / 11n):**
- mAP75 is 0.712 / 0.718.
- AP_small is 0.215 / 0.226, AP_medium 0.550 / 0.561, AP_large 0.753 / 0.760.
- recall@300 is 0.684 / 0.692.

## Table 2b: Class labels, zero-shot

**How to read it:**
- **Class-aware AP:** the same as mAP, but a detection counts only if its box is right **and** its class is right.
- **Label accuracy:** of the vehicles the model found (confidence ≥ 0.25, box IoU ≥ 0.5), the share given the right class.
- **Balanced accuracy:** the mean of the car, bus and others accuracies, so that the very common cars do not hide the rare classes.

| | YOLOv8n | YOLO11n |
|---|---:|---:|
| Class-agnostic mAP50 / mAP50-95 (boxes only, from Table 2) | 0.875 / 0.598 | 0.880 / 0.607 |
| Class-aware AP50 / AP50-95: **car** | 0.867 / 0.586 | 0.873 / 0.597 |
| Class-aware AP50 / AP50-95: **bus** | 0.878 / 0.637 | 0.856 / 0.626 |
| Class-aware AP50 / AP50-95: **truck** (UA-DETRAC "others") | **0.511 / 0.387** | **0.481 / 0.375** |
| Class-aware mean of the 3 classes, AP50 / AP50-95 | 0.752 / 0.537 | 0.737 / 0.533 |
| Label accuracy, all found vehicles [95% CI] | 97.3% [96.5, 98.1] | 97.4% [96.4, 98.2] |
| Label accuracy: car / bus / others | 99.3% / 95.4% / **44.8%** | 99.5% / 92.9% / **52.0%** |
| **Balanced label accuracy** | **79.8%** | **81.5%** |
| Label accuracy: sunny / cloudy / rainy / night | 99.1 / 98.0 / **94.5** / 98.6% | 99.1 / 98.1 / **94.8** / 98.5% |
| Found vehicles scored for labels | 48,559 | 47,910 |

**Confusion matrix** (`classification_confusion.png`, `classification_confusion.csv`): what each true vehicle was called at confidence ≥ 0.25.

| True class | YOLOv8n: called car / bus / truck / missed | YOLO11n: called car / bus / truck / missed |
|---|---|---|
| car (51,311) | 41,075 / 53 / 215 / 9,966 | 40,850 / 34 / 150 / 10,275 |
| bus (6,517) | 130 / 5,537 / 136 / 713 | 176 / 5,062 / 210 / 1,069 |
| van (3,489, not scored) | 2,084 / 113 / 351 / 941 | 2,010 / 71 / 417 / 991 |
| others (1,625) | 579 / 199 / 631 / 215 | 465 / 219 / 742 / 199 |

Almost no vehicle was called "motorcycle": 4 for YOLOv8n (2 cars, 1 bus, 1 others) and 2 cars for YOLO11n. That column is left out above.

**What it shows:**
- **Cars and buses are labelled almost perfectly.** When the model finds one, it gets the class right 93–99.5% of the time. Their class-aware AP50 (0.86–0.88) is close to the box-only score, so for these classes the remaining errors are about finding and boxing, not naming.
- **"Others" (trucks and other large vehicles) is the weak class.** Only 45–52% get the right label. YOLOv8n calls 41% of them "car" (579 of 1,410 found) and 14% "bus". This is the cause of the low class-aware truck AP (0.48–0.51).
  - A likely reason is that UA-DETRAC's "others" mixes trucks, lorries and other unusual vehicles. Many of these look like the cars, pickups or buses in COCO photos.
- **Vans are mostly called "car"** (82% of found vans for YOLOv8n, 80% for YOLO11n), the rest "truck" or "bus". This is reasonable given that COCO has no van class.
- **About 1 in 5 cars is not found at confidence ≥ 0.25** (9,966 of 51,311 for YOLOv8n). That is a box problem (missed detections), not a label problem.
- **Rain also hurts labels** (about 94.5% accuracy vs about 99% when sunny), matching the rain gap in the box results.
- **The overall 97% accuracy is misleading on its own:** 85% of found vehicles are cars, which are easy. The balanced accuracy (80–82%) is the fairer single number.
- The two models are close. YOLO11n labels "others" better (52% vs 45%) but buses slightly worse. No bootstrap test was run on per-class differences, so treat them as indicative.

## Table 3: Speed (batch 1, 640 px, PyTorch, end to end)

| Model | GPU (RTX 4060 Laptop) | CPU (Ryzen 9 7945HX) |
|---|---:|---:|
| YOLOv8n | 7.4 ms (135 FPS) | 20.2 ms (49 FPS) |
| YOLO11n | 9.0 ms (111 FPS) | 21.1 ms (47 FPS) |

These were measured on an idle machine, from `fps_results.csv`. Laptop timings vary between runs: earlier clean runs of the same code measured YOLOv8n at 6.1–6.3 ms on GPU and 12.9–15.1 ms on CPU. So quote speed as a range (YOLOv8n roughly 135–165 FPS on GPU and 50–78 FPS on CPU), not as an exact value. Both models are well above real time (25 FPS).

## Table 4: Protocol robustness (boxes)

**Masked vs raw frames (mAP50).**

| Model | Legacy: ignored regions painted black | Fair: raw frames + official filtering |
|---|---:|---:|
| YOLOv8n | 0.767 | 0.875 |
| YOLO11n | 0.770 | 0.880 |

The legacy protocol understated mAP50 by about 11 points. It blacked out the ignored regions but still counted the 5,458 ground-truth boxes (8%) lying mostly inside them, which turned them into guaranteed misses.

**Sensitivity: one setting changed at a time (all frames, v8n / 11n).**

| | Headline | car+bus+truck only | All 80 classes | 960 px |
|---|---:|---:|---:|---:|
| mAP50 | 0.875 / 0.880 | 0.882 / 0.885 | 0.822 / 0.822 | 0.899 / 0.906 |
| mAP50-95 | 0.598 / 0.607 | 0.602 / 0.610 | 0.567 / 0.572 | 0.632 / 0.641 |
| AP_small | 0.215 / 0.226 | 0.219 / 0.228 | 0.117 / 0.115 | 0.288 / 0.311 |

- **Class filter.** Dropping motorcycle changes mAP50 by under 1 point. Its false positives are riders on scooters, which UA-DETRAC leaves unlabeled. Using no filter at all costs 5–6 points, from person and other non-vehicle detections. The conclusion does not depend on the filter.
- **Resolution.** At 960 px (UA-DETRAC's native width), mAP50 gains about 2.5 points and AP_small rises from 0.22 to 0.29–0.31. So shrinking to 640 explains part of the small-vehicle misses, but not most of them.

## Verdict: not sufficient, and the weaknesses are specific

**Boxes.** mAP50 of about 0.88 (0.90 at native resolution) is close to the "already high" zone at the lenient IoU 0.5 threshold. The case for fine-tuning rests on the metrics that remain weak. The rain gap and model differences have confidence intervals; AP_small has none yet, but its values are far below the other scores:
1. **Boxes are only moderately tight.** mAP50-95 is about 0.60 and mAP75 about 0.71.
2. **Small, distant vehicles are poorly detected.** AP_small is 0.22 overall and 0.08 at night.
3. **Rain is a real weakness at mAP50.** It costs about 10 mAP50 points against sunny (CI excludes 0).
   - At the strict mAP50-95 the gap (−0.07) is not significant: CI [−0.17, 0.02] for YOLOv8n.
   - Rainy videos are also much busier (17.1 vs 6.9 vehicles per frame), so rain itself is not proven to be the only cause.
   - Night is not significantly worse at mAP50; its weakness is small vehicles.

**Labels.**

4. **Labels are good for cars and buses but poor for "others"/trucks.** Balanced label accuracy is 80–82%, "others" accuracy 45–52%, and class-aware truck AP 0.48–0.51. The COCO class set cannot represent UA-DETRAC's van class at all.

**Models.**

5. **The two models are close.** At mAP50 the difference (+0.005) is not significant. YOLO11n is slightly but significantly better at mAP50-95 (+0.009). Keep both. YOLOv8n is a little faster; both are well above real time on GPU and CPU.

**Implication for the coursework.** Do not switch models. Fine-tune on the 60 UA-DETRAC **training** videos (`DETRAC-Train-Annotations-XML`), and report gains in:
- mAP50-95
- AP_small, especially at night
- the rainy gap
- the label measures: class-aware AP per class, balanced accuracy and "others" accuracy

Training on UA-DETRAC's own four classes (car, bus, van, others) also fixes the missing van class, which zero-shot COCO models cannot do.

## Suggested contributions (each targets a measured weakness)

| Technique | Targets | Success measure (same code, same frames) |
|---|---|---|
| Transfer-learning ladder: head-only probe → partial unfreeze (neck + head) → full fine-tune, on UA-DETRAC **train** sequences | mAP50-95, mAP75 | gain per added layer depth vs. compute |
| Small-object methods: native/higher input size, tiled inference (e.g. SAHI), extra P2 head | AP_small (0.22; night 0.08) | AP_small at matched FPS |
| Weather robustness: synthetic rain/blur augmentation, condition-specific fine-tuning | rainy − sunny gap (−0.10) | gap CI moves to include 0 |
| Class-aware fine-tuning on UA-DETRAC's 4 classes (car, bus, van, others) | "others" accuracy (45–52%), class-aware truck AP (0.48–0.51), no van class | per-class AP and balanced accuracy |

## Caveats
- Box results are class-agnostic. Label results cover car, bus and others→truck only; van cannot be scored zero-shot.
- Label accuracy is measured at confidence ≥ 0.25 on found vehicles. It describes naming, not finding: missed vehicles are counted in the confusion matrix, not in the accuracy.
- Some very distant vehicles are unlabeled; UA-DETRAC handles this with ignored regions.
- Per-condition CIs are wide (8–12 videos each). Treat single-condition differences under about 5 points as unresolved.
- One dataset from one city (Beijing). Generalisation to other cameras is not tested.
- Never train on the 40 UA-DETRAC test sequences.
