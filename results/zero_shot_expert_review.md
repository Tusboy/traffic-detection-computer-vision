# Expert Review: Zero-Shot YOLOv8n / YOLO11n on UA-DETRAC

*Reviewer's evaluation of `results/` (baseline) and `object_detection_finetuning_YOLO_model.md` (plan).*

**Sources.** Every number below comes from the CSV files in `results/`, or is simple arithmetic on them (the working is shown). Statements marked **Expectation** or **Hypothesis** are my reasoning. They are not measured results.

---

## 1. Executive verdict

**Boxes (localization): good at finding vehicles, mediocre at fitting them, poor on distant ones.**
- At the lenient IoU 0.5, both models find and roughly box most vehicles: class-agnostic mAP50 is 0.875 (YOLOv8n) and 0.880 (YOLO11n).
- Box quality drops sharply under stricter matching:
  - mAP75 is 0.712 / 0.718 and mAP50-95 is 0.598 / 0.607. About 0.28 of AP is lost between IoU 0.5 and the 0.5–0.95 average.
  - Small vehicles are poorly served: AP_small is 0.215 / 0.226.
- The most important single number is **mAP50-95 ≈ 0.60**. It measures what a downstream user (tracking, speed estimation, lane assignment) actually needs, and it has the most headroom.
- Verdict: adequate for coarse daytime counting, not adequate as a precise traffic sensor.

**Labels (classification): excellent on cars and buses, failing on "others", blind to vans.**
- The headline label accuracy of 97.3% / 97.4% is dominated by cars, which are 85% of found vehicles (41,345 / 48,559 for YOLOv8n).
- The decisive number is **"others" label accuracy of 44.8% / 52.0%**. The decisive structural fact is that **van cannot be predicted at all**.
- The most useful finding of this review comes from decomposing the confusion matrix. Of all errors on the scored classes at conf ≥ 0.25, **89% (YOLOv8n) and 90% (YOLO11n) are finding errors (missed vehicles), not naming errors** (Section 4.2). For the common classes, the label problem is mostly a detection problem.

---

## 2. Evaluation methodology review

### 2.1 Strengths (an examiner would credit these)

1. **The ignored-region fix is correct and important.**
   - The legacy masked protocol understated mAP50 by about 0.11: 0.767 vs 0.875 for YOLOv8n, and 0.770 vs 0.880 for YOLO11n (`protocol_comparison.csv`).
   - Running the models on raw frames and filtering by IoA afterwards matches the spirit of the official UA-DETRAC evaluation.
2. **Inference settings are the standard COCO ones** (conf 0.001, max_det 300), and metrics come from pycocotools. The numbers are comparable to the literature.
3. **The bootstrap resamples whole videos.** Frames within a video are near-duplicates, so a frame-level bootstrap would give far too narrow CIs. Pairing the model comparisons on the same resamples is the correct design.
4. **Finding and naming are evaluated separately**, and balanced accuracy is reported next to overall accuracy. Many student reports skip both.
5. **Sensitivity runs** (class filter, 960 px) isolate causes, one factor at a time.

### 2.2 Threats to validity

| # | Issue | Why it matters | Severity |
|---|---|---|---|
| T1 | **Videos are not independent sites.** UA-DETRAC's 100 sequences come from far fewer camera locations than 100. Several test videos share a scene; the two cloudy panels in `qualitative_*.png` show the same overpass. | The bootstrap treats 40 videos as 40 independent draws, so the CIs are probably **too narrow**. A cluster (site-level) bootstrap would be more honest. Also check whether train and test videos share sites. If they do, fine-tuning gains partly measure scene familiarity rather than generalization. | High (for interpretation) |
| T2 | **Weather is confounded with site and density.** Each weather level is a different set of videos. | The rainy − sunny gap (−0.097 [−0.166, −0.029] for YOLOv8n) is real for these videos, but not proven to be caused by rain. One partial de-confound sits in the data: cloudy is almost as busy as rainy (16.5 vs 17.1 GT/frame, 8.1% vs 8.9% small) yet scores 0.887 vs 0.829 mAP50. So density alone is an unlikely full explanation. This comparison is not CI-tested. | Medium |
| T3 | **Strata are small** (8–12 videos). | A percentile bootstrap with 8 units is coarse. The per-weather CIs are 0.08–0.12 wide (e.g. night 0.830–0.952). | Medium |
| T4 | **AP_small has no CI anywhere** (`bootstrap_ci.csv` covers only mAP50 and mAP50-95). | The baseline report calls the small-object weakness "significant". That is untested. AP_small is also the fine-tuning plan's primary endpoint. | High (for the plan) |
| T5 | **The small-object counts include ignored-region GT.** In `dataset_stats.csv`, small + medium + large equals `boxes`, which includes the 5,458 ignored GT. | The scored number of small vehicles is unknown, and may be well below 4,794 (night ≤ 370). Night AP_small (0.067 / 0.079) may rest on a few hundred objects from 12 videos. | Medium |
| T6 | **The van exclusion** removes 3,489 GT (5.5% of the 62,942 in the confusion matrix) from the label metrics. They still count in the class-agnostic box metrics. | This is reasonable, but the report must state that van recognition is impossible, not merely unscored. Vans are also harder to *find*: 27.0% / 28.4% are missed at conf ≥ 0.25, against 19.4% / 20.0% of cars. | Low (if stated) |
| T7 | **The conf ≥ 0.25 threshold makes the label metrics depend on calibration.** | YOLO11n has higher car AP50 (0.873 vs 0.867), yet misses *more* cars at 0.25 (10,275 vs 9,966). It also misses 50% more buses (1,069 vs 713) while its bus AP50 is only 0.023 lower. Threshold-based counts mix ability with score calibration. Report class-aware AP (threshold-free) as the primary label metric, and accuracy at two or three thresholds as secondary. | Medium |
| T8 | **NMS mode.** Class-aware AP uses per-class NMS, so one ambiguous vehicle can receive both a "car" and a "truck" box. A deployed system with agnostic NMS cannot. | Per-class NMS slightly flatters class-aware AP for ambiguous classes (others, van). The report should also say which NMS produced the detections behind the label-accuracy figures. | Low |
| T9 | **Taxonomy mismatch.** UA-DETRAC "others" is not COCO "truck". | Part of the 45–52% is a label-space mismatch, not a perception failure. Any fine-tuned model trained on UA-DETRAC labels will gain here "for free". Present that gain as *label-space alignment*. | Medium (framing) |
| T10 | **Annotation style.** In the qualitative panels, several green GT boxes are visibly offset from, or narrower than, the vehicle (e.g. the dark sedan in cloudy panel 1). | mAP75 and mAP50-95 partly measure agreement with UA-DETRAC's box convention. After fine-tuning, part of any mAP75 gain will be "learning the annotator's style". This is legitimate on this benchmark, but say so. | Low–Medium |
| T11 | **Unlabelled two-wheelers.** Scooter riders are detected (red boxes) but not annotated. | The cost is small: dropping the motorcycle class changes mAP50 by +0.006 / +0.005. Handled adequately. | Low |

### 2.3 Critique of `baseline_report.md`

The report is careful and above the usual undergraduate standard. Corrections needed:

1. **"All (frame-weighted)" is mislabelled.** Pooled COCO AP is weighted by objects, not frames. Line 38 says conditions "with more frames (night) weigh more". That is wrong.
   - Scored GT boxes (boxes − ignored): rainy 20,355 (32.3%), cloudy 19,451 (30.9%), night 15,712 (25.0%), sunny 7,425 (11.8%).
   - The busy, weak rainy condition dominates. That is why "all" (0.875) is below "macro" (0.886).
2. **"All of them significant"** (Verdict) is not supported for AP_small or box tightness, which have no CIs (T4). Only the rain gap at mAP50 and the model difference at mAP50-95 are bootstrap-supported.
3. **recall@300 = 0.69 is averaged over IoU 0.50–0.95.** It does not mean "31% of vehicles missed". At IoU 0.5 and conf ≥ 0.25, the confusion matrix gives a car recall of about 80%.
4. **"Rain also hurts labels"** (94.5% vs 99.1%) has no CI, and the class mix per weather is not reported. If rainy videos contain more buses or "others", the drop could be a class-mix effect.
5. **Missing:** the finding-vs-naming decomposition (Section 4.2), per-class bootstrap CIs, and Table 1 size counts restricted to the scored GT.

---

## 3. Localization analysis

### 3.1 Box tightness

| (all frames) | YOLOv8n | YOLO11n |
|---|---:|---:|
| mAP50 | 0.875 | 0.880 |
| mAP75 | 0.712 | 0.718 |
| mAP50-95 | 0.598 | 0.607 |
| mAP75 / mAP50 | 0.813 | 0.816 |
| mAP50-95 / mAP50 | 0.684 | 0.690 |

- The mAP50-95/mAP50 ratio is almost constant across weather (0.676–0.694 over all eight model × condition cells). So **looseness is a property of the model–annotation pairing, not of the conditions**.
- Rain is the exception at mAP75: mAP75/mAP50 is 0.766 for YOLOv8n rainy, against 0.821–0.845 elsewhere. Rain hurts tight boxes more than coarse finding.
- The 960 px run shows that part of the looseness comes from resolution:
  - mAP75 rises more than mAP50 (+0.048 vs +0.024 for v8n, +0.051 vs +0.026 for 11n).
  - At 640 px a box edge is quantized on a grid 1.5× coarser than native, and for small and medium vehicles that costs IoU.

### 3.2 Object size: where the AP is actually lost

| Size (share of all 68,401 GT) | GT count | AP (v8n / 11n) |
|---|---:|---:|
| small (7.0%) | 4,794 | 0.215 / 0.226 |
| **medium (67.2%)** | **45,943** | **0.550 / 0.561** |
| large (25.8%) | 17,664 | 0.753 / 0.760 |

**The key observation for the plan.** Medium vehicles are two-thirds of the data and sit at AP 0.55. Small vehicles are 7% (a weaker claim once ignored GT is removed). Even a large AP_small gain moves overall mAP50-95 little. A medium-object gain moves it a lot. The plan's exclusive focus on small vehicles targets the most visible weakness, but not the largest one.

### 3.3 Weather

- **Rain:** the rainy − sunny mAP50 gap is −0.097 [−0.166, −0.029] for YOLOv8n and −0.098 [−0.175, −0.017] for YOLO11n. Both are significant. At mAP50-95 the gaps (−0.073 and −0.067) are not significant.
- **Night:** at mAP50 night is not distinguishable from sunny (CIs include 0). Night AP_small (0.067 / 0.079) is the lowest of all cells, but rests on few objects (T5).
- **Resolution closes part of the rain gap.** At 960 px the rainy − sunny mAP50 gap is −0.068 for both models (arithmetic on `sensitivity_results.csv`, no CI). About 30% of the gap disappears without training ((0.097 − 0.068) / 0.097).
  - Rainy AP_small gains the most from 960 px: +0.118 (v8n) and +0.136 (11n).
  - **Hypothesis:** a large part of the "rain" effect is small or blurred distant vehicles in busy rainy scenes. Rain as a photometric corruption explains only part of it.

### 3.4 What the sensitivity runs reveal

| Change (all frames) | ΔmAP50 v8n / 11n | ΔAP_small v8n / 11n | Interpretation |
|---|---|---|---|
| drop motorcycle | +0.006 / +0.005 | +0.003 / +0.002 | Unlabelled scooters cost little. |
| all 80 classes | −0.053 / −0.058 | **−0.098 / −0.111** | Non-vehicle detections hurt small objects most. At night mAP50 drops −0.092 / −0.088. **Hypothesis:** lights and signs produce small false positives, and agnostic NMS may suppress vehicle boxes. The class filter is essential. |
| 960 px | +0.024 / +0.026 | +0.073 / +0.085 | Resolution matters, but AP_small is still only 0.288 / 0.311. Most of the small-object deficit is **representational, not pixel-count**, and that is exactly what fine-tuning can address. |

### 3.5 Model comparison

- YOLO11n − YOLOv8n:
  - mAP50: +0.005 [−0.002, 0.011], not significant.
  - mAP50-95: **+0.009 [0.004, 0.014]**, significant but practically negligible (under 1 AP point).
- Speed: YOLO11n is 22% slower on GPU in this run (9.0 vs 7.39 ms). That difference is about the size of the run-to-run variation seen for YOLOv8n (6.1–7.4 ms), so the speed ranking is also not firmly resolved. On CPU the 4.5% gap (21.1 vs 20.2 ms) is well inside the noise (12.9–20.2 ms for YOLOv8n).
- **Verdict:** the models are interchangeable for this task. Choose one for the ablations.

---

## 4. Classification analysis

### 4.1 Per-class AP and accuracy

| Class | AP50 v8n / 11n | Label acc. v8n / 11n | Recall at conf ≥ 0.25 v8n / 11n | End-to-end correct* v8n / 11n |
|---|---|---|---|---|
| car (51,311) | 0.867 / 0.873 | 99.3% / 99.5% | 80.6% / 80.0% | 80.1% / 79.6% |
| bus (6,517) | 0.878 / 0.856 | 95.4% / 92.9% | 89.1% / 83.6% | 85.0% / 77.7% |
| others→truck (1,625) | **0.511 / 0.481** | **44.8% / 52.0%** | 86.8% / 87.8% | **38.8% / 45.7%** |
| balanced | — | 79.8% / 81.5% | — | — |

\*Found **and** correctly named, divided by all GT of that class (from `classification_confusion.csv`).

- "Others" are found as well as other vehicles (recall 87–88%) but named wrongly half the time. This is a **pure naming failure**.
- Cars are named almost perfectly but missed 20% of the time. This is a **pure finding failure**.
- Predicted "truck" is unreliable as well. Among non-van matches, only 64.3% (v8n: 631 / (631 + 215 + 136)) and 67.3% (11n) of "truck" predictions are true "others".
- **Bus: YOLOv8n is better on every bus metric.** Its bus AP50 is 0.878 vs 0.856, and YOLO11n misses 356 more buses at conf 0.25. These per-class differences have no CIs, so they are indicative only (T7).
  - **Hypothesis:** articulated buses, which are common in these Beijing scenes, are sometimes split into two boxes. This can be checked on the qualitative frames.

### 4.2 Error decomposition: finding vs naming (scored classes, conf ≥ 0.25)

| | YOLOv8n | YOLO11n |
|---|---:|---:|
| Scored GT (car + bus + others) | 59,453 | 59,453 |
| Found and correctly named | 47,243 (79.5%) | 46,654 (78.5%) |
| Found but misnamed (naming errors) | 1,316 (2.2%) | 1,256 (2.1%) |
| Missed (finding errors) | 10,894 (18.3%) | 11,543 (19.4%) |
| **Finding share of all errors** | **89.2%** | **90.2%** |
| Share of naming errors coming from "others" | 59.2% (779) | 54.5% (684) |

- "Others" is 2.7% of scored GT (1,625 / 59,453) but causes more than half of all naming errors.
- Naming quality is therefore a **rare-class** problem. Finding quality is a **common-class** problem.
- These need different remedies: class-balanced training for the first, domain adaptation and resolution for the second.

### 4.3 Vans

- Of the vans found, 81.8% (v8n) and 80.5% (11n) are called "car", 13.8% / 16.7% "truck" and 4.4% / 2.8% "bus".
- For a counting application that merges van and car, this is harmless. For any application that needs vans, the zero-shot model scores 0% by construction.
- Vans also have the highest miss rate of any class (27–28%).

### 4.4 Weather and labels

- Label accuracy on found vehicles is 94.5% / 94.8% in rain, against 98.0–99.1% elsewhere. No CI is available, and the class mix per weather is unknown (Section 2.3, point 4).
- Treat this as **unresolved** until per-weather class counts and a per-weather bootstrap are produced.

---

## 5. Accuracy determination: scorecard

| Capability | Evidence | Grade |
|---|---|---|
| Finding vehicles (IoU 0.5) | mAP50 0.875 / 0.880; car recall ≈ 80% at conf 0.25 | **B+** (good) |
| Tight boxes | mAP75 0.71; mAP50-95 0.60; ratio stable across weather | **C** (moderate) |
| Medium vehicles (67% of GT) | AP_medium 0.55 / 0.56 | **C** |
| Small vehicles | AP_small 0.22 (0.29–0.31 at 960 px); no CI | **D** (poor) |
| Rain | mAP50 −0.10 vs sunny, significant; confounded with site and density | **C−** |
| Night | mAP50 not significantly worse; AP_small 0.07–0.08 on few objects | **B− / unresolved** |
| Naming common classes (car, bus) | 99.3–99.5% / 92.9–95.4% | **A** |
| Naming rare classes (others) | 44.8–52.0%; truck AP50 0.48–0.51 | **F** |
| Naming vans | impossible (no COCO class) | **N/A, functionally F** |
| Speed | 7.4–9.0 ms GPU, 20–21 ms CPU at 640 px; all far above 25 FPS | **A** |

**Overall accuracy statement.** On UA-DETRAC test, COCO-pretrained nano YOLOs:
- find about 80% of vehicles at a usable threshold;
- place boxes with moderate precision (mAP50-95 ≈ 0.60);
- name cars and buses reliably, but name other heavy vehicles at roughly chance level among three options, and cannot name vans.

---

## 6. Where fine-tuning can contribute (ranked)

**Ground rules for every experiment:**
- same 5,625 test frames and fair protocol;
- paired video-bootstrap differences, with CIs;
- model selection on the 6 validation videos only;
- an **explicit optimizer and lr0** in every run. Ultralytics' default `optimizer=auto` picks the optimizer from the iteration count and *ignores* `lr0`, so a change of batch size or epochs could silently change the optimizer between arms.

**Practical tip.** Convert the training data once, with 4-class labels (car 0, bus 1, van 2, others 3). The single-class arm then uses the same files with `single_cls=True`, so there is no second conversion. For each run, also add the **training seed** as a source of variance (see #1).

### #1: Full fine-tuning with UA-DETRAC's four classes (domain and label-space adaptation)

| | |
|---|---|
| **Targets** | mAP50-95 0.598 / 0.607; AP_medium 0.55; "others" accuracy 44.8–52.0%; truck AP50 0.48–0.51; vans unscorable |
| **Technique** | Transfer learning from COCO weights; all layers trainable; nc = 4 |
| **Experiment** | YOLOv8n, 640 px, 50 epochs with patience 15, `optimizer="SGD"` with an explicit lr0, seeds 0, 1, 2. Compare with zero-shot 640. |
| **Success metric** | Class-agnostic mAP50-95 (agnostic NMS, as in the baseline), paired bootstrap Δ with CI. Labels: class-aware AP for car, bus and others (zero-shot others = COCO truck), balanced accuracy, plus van AP (fine-tuned model only). Add a per-class bootstrap. |
| **Seeds** | Report the spread across the 3 seeds next to the bootstrap CI. The video bootstrap captures test-set variance only, not training randomness. |
| **Cost** | The plan estimates about 1–1.5 h per run at 640, so about 3–4.5 h for 3 seeds. A nano model at batch 32 and 640 px fits in 8 GB. |
| **Expectation** | Large mAP50-95 and "others" gains, because the domain (fixed elevated viewpoint, UA-DETRAC box convention) and the label space both change. This is reasoning, not a measurement. |
| **Risk and fallback** | Low. Even a modest gain is publishable with its CI. Frame the "others" gain as label-space alignment (T9). |

### #2: Does class supervision cost box quality? (4-class vs `single_cls`)

| | |
|---|---|
| **Targets** | The design question behind the plan's `single_cls=True` choice |
| **Experiment** | Identical to #1 seed 0, but with `single_cls=True`. |
| **Success metric** | Paired Δ class-agnostic mAP50-95 and AP_small, 4-class minus 1-class. |
| **Cost** | One run, about 1–1.5 h. |
| **Expectation** | A difference near zero. That would justify using one 4-class model for both outputs. |
| **Risk and fallback** | None. Either outcome is a clean, publishable answer. If the CI includes 0, conclude "labels are free". |

### #3: Fine-tuning at 960 px (native width)

| | |
|---|---|
| **Targets** | AP_small 0.215; rainy gap −0.097; mAP75 0.71 |
| **Evidence it will help** | Zero-shot 960 already gives +0.073 / +0.085 AP_small, +0.048 / +0.051 mAP75, and shrinks the rainy gap to −0.068. |
| **Experiment** | The best #1 configuration, retrained at 960 (batch 16). Compare with #1 at 640 (H2 in the plan), and with zero-shot 960. |
| **Success metric** | Δ AP_small and Δ mAP50-95 with bootstrap CIs (extend the bootstrap to AP_small, as the plan already does); the rainy − sunny gap at 960. Measure speed at 960. |
| **Cost** | About 2–3 h (plan estimate). |
| **Risk and fallback** | Gains may not add to the fine-tuning gain. A "sub-additive" result is still a finding. |

**Drop the 1280 px arm.** Native frames are 960 px wide, so 1280 only up-samples. It adds no information, costs 4–5 h, and duplicates what SAHI tests more cheaply.

### #4: Measuring and mitigating forgetting (the issue #10038 question for closed-set models)

**Why it needs its own design.** With nc = 4 or `single_cls`, the 80-class classification layer is replaced. Forgetting of the COCO classes is then total by construction, so there is nothing to measure. Two measurable versions exist:

- **(a) Vehicle generalization.** Evaluate every fine-tuned model, class-agnostically, on the COCO val2017 vehicle classes (car, bus, truck and motorcycle merged into "vehicle", agnostic NMS). Compare with zero-shot. This asks whether specialization to Beijing CCTV hurts vehicle detection in ordinary photos. It needs only the val2017 download (5,000 images, under 1 GB).
- **(b) True retention (direct analogue of #10038).** Fine-tune *with the 80-class COCO head kept*. Map UA-DETRAC labels to COCO ids: car→2, bus→5, others→7, van→2 (the model's own majority choice; state this as a limitation). Then measure:
  - all-80-class mAP50-95 on COCO val2017 before and after;
  - the UA-DETRAC gain, with exactly the same label mapping as the zero-shot label evaluation (fully apples-to-apples).

**Mitigation arms** (the thread's untested suggestions, now tested). Each runs at 640 with the 80-class head:

| Arm | What changes |
|---|---|
| R-full | all layers trainable, reference lr0 |
| R-frozen | backbone frozen (v8n `freeze=10`) |
| R-lowLR | lr0 × 0.1 |
| R-replay | a training list mixing UA-DETRAC with COCO images, e.g. half of val2017. Ultralytics accepts a `.txt` image list. Evaluate forgetting on the other half only. |

- **Success metric:** a 2-D trade-off plot of Δ UA-DETRAC mAP50-95 against Δ COCO mAP50-95, one point per arm, with CIs. Bootstrap over COCO images for the COCO axis.
- **Cost:** about 1–1.5 h per arm; COCO evaluation takes minutes for a nano model.
- **Risk:** the replay arm needs care with the image list, and the van→car mapping is imperfect.
- **What is publishable anyway:** a measured trade-off curve is a stronger contribution than the thread itself. Even "freezing costs X target AP and saves Y COCO AP" is a clear result. Relevant background: Kirkpatrick et al. (PNAS 2017) on catastrophic forgetting, and Li & Hoiem (ECCV 2016), "Learning without Forgetting".

### #5: Rebalancing the rare class ("others")

| | |
|---|---|
| **Targets** | "Others" accuracy 44.8–52.0%; truck/others AP50 0.48–0.51; predicted-truck precision 64–67% |
| **Technique** | Oversample training frames that contain "others" (repeat their paths in the train `.txt`; check that the logged image count rises, or copy the files), e.g. ×3 |
| **Experiment** | #1 seed 0 with versus without oversampling. Count "others" boxes per training video first: if they concentrate in a few videos, expect wide CIs. |
| **Success metric** | Per-class AP for others and balanced accuracy, with a **per-class** paired bootstrap; check that car AP does not fall. |
| **Cost** | About 1–1.5 h. |
| **Risk and fallback** | "Others" is heterogeneous; the tow truck in the rainy panels is an example. Gains may be small. A null result with a CI, plus a confusion matrix showing where "others" still go, is publishable. |

### #6: Transfer-depth ladder (keep, but on one model)

- **Targets:** the "how deep must adaptation go" question (plan H1).
- **Experiment:** head-only / backbone-frozen / full at 640, YOLOv8n only.
- **Shortcut:** if #4(b) is run, the R-frozen and R-full arms already *are* two rungs of the ladder. Add the head-only rung to complete it.
- **Cost:** about 0.5–1 h per frozen rung.
- **Contribution:** together with #4, one figure answers both "how much adaptation helps" and "how much it costs in forgetting". Yosinski et al. (NeurIPS 2014) is the standard reference on layer transferability.

### #7: Small-object inference levers (SAHI; P2 head optional)

- **Targets:** AP_small 0.215 / 0.226.
- **SAHI** needs no training: run it once on the best fine-tuned model selected *on validation* (Akyon et al., ICIP 2022). Report Δ AP_small against the speed cost.
- **P2** (YOLOv8n-p2 at 960) costs 3–4 h for a target that is only 7% of the GT. Make it optional.
- **Risk:** even large AP_small gains barely move mAP50-95 (Section 3.2). Say this explicitly.

### #8: Weather analysis of the fine-tuned models (no extra training)

- **Targets:** the rainy gap of −0.097 and night AP_small.
- **Experiment:** per-weather paired Δ (fine-tuned − zero-shot) for every model above. Add a **"gap closure" statistic**: (gap_FT − gap_ZS), bootstrapped.
- **Optional extra:** photometric augmentation (blur and brightness) only if time remains. The training set has just 10 rainy videos, so expect noisy estimates.

---

## 7. Critique of the current fine-tuning plan

**Keep (it is good work).**
- The video-level train/val split, and the rule never to use test videos for training.
- Black-painting ignored regions in training, with GT inside them dropped.
- An evaluation identical to the baseline, with the bootstrap validated against torchmetrics.
- The smoke test, resumable runs, and the speed-vs-accuracy figure.

**Change.**
1. **Labels.** Train with 4 classes and keep `single_cls` only as the #2 ablation. As written, the plan cannot measure or improve the classification weaknesses, which are half of the stated evaluation.
2. **Primary endpoint.**
   - AP_small covers 7% of GT, rests on few objects at night, and has no baseline CI.
   - Make **class-agnostic mAP50-95** the primary box metric, and **per-class AP plus balanced accuracy** the primary label metrics. Keep AP_small as a pre-registered secondary.
   - Note that Ultralytics picks `best.pt` with a validation fitness dominated by mAP50-95, which is consistent with this choice.
3. **Test-set model selection.** Step 6.5 picks `BEST` *by test AP_small* for SAHI and for Figure C. That breaks the plan's own golden rule. Select by validation mAP50-95 (or validation AP_small) instead.
4. **Seeds.** One seed per configuration cannot separate a 0.01 rung difference from training noise. Use 3 seeds for the headline configuration, and report the seed spread next to the bootstrap CIs.
5. **Optimizer.** Set `optimizer` and `lr0` explicitly in every run (see Section 6).
6. **Run the ladder on one model.** The models differ by under 1 AP point, so running the ladder on both doubles the cost for no new information. Replicate only the headline configuration on YOLO11n.

**Add.**
- The forgetting measurement (#4).
- Per-class and AP_small bootstrap CIs.
- A check for shared camera sites between train and test.
- The finding/naming decomposition for every fine-tuned model.

**Drop or defer.**
- E5 (1280 px), because it is up-sampling only.
- The P2 head (optional).
- SAHI on the zero-shot model (it adds little once a fine-tuned model exists).

### Recommended minimum experiment set

Per-run times are the plan's own estimates for the RTX 4060 Laptop.

| ID | Run | Answers | GPU time |
|---|---|---|---|
| M0 | Zero-shot v8n and 11n on COCO val2017 (vehicle-agnostic and all-80) | Forgetting reference | < 0.5 h |
| M1 | v8n, 4-class, full, 640, seeds 0/1/2 | #1, seed variance | 3–4.5 h |
| M2 | v8n, `single_cls`, full, 640, seed 0 | #2 | 1–1.5 h |
| M3 | v8n, 4-class, full, 960, seed 0 | #3 | 2–3 h |
| M4 | v8n, 80-class head, backbone-frozen, 640 | #4(b), #6 | 0.5–1 h |
| M5 | v8n, 80-class head, full, 640 | #4(b), #6 | 1–1.5 h |
| M6 | 11n, 4-class, full, 640, seed 0 | Generality across models | 1–1.5 h |
| | **Total** | | **≈ 9–14 h** |

These fit comfortably in 1–2 weeks of overnight runs. If time remains, add in this order:
1. R-lowLR and R-replay (#4);
2. "others" oversampling (#5);
3. SAHI on M3 (#7);
4. the head-only rung (#6).

---

## 8. Recommended next steps (prioritised checklist)

1. [ ] Fix the baseline report:
   - relabel "all" as *object-weighted*;
   - remove "all of them significant";
   - correct the recall@300 wording;
   - give Table 1 size counts on scored GT only.
2. [ ] Add bootstrap CIs for AP_small, and per-class CIs for the label metrics (AP and accuracy) on the existing zero-shot records.
3. [ ] Add the finding/naming error decomposition table (Section 4.2) to the report.
4. [ ] Check whether train and test videos share camera sites. State the result as a limitation, or use it to define a cluster bootstrap.
5. [ ] Convert the training data once with 4-class labels; prepare COCO-id labels for M4–M5.
6. [ ] Set an explicit optimizer and lr0. Run the smoke test, then M1 seed 0.
7. [ ] Run M2, M3, M5, M4, M6, then M1 seeds 1–2.
8. [ ] Download COCO val2017 and evaluate M0 and every model on it.
9. [ ] Choose SAHI and qualitative targets by validation score only.
10. [ ] Report every claim as Δ [95% CI], with the seed spread, and keep "expectation" separate from "result".

---

### References (well-established works only)

- Akyon, Altinuc & Temizel. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* ICIP 2022.
- Efron & Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
- Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* PNAS 2017.
- Li & Hoiem. *Learning without Forgetting.* ECCV 2016.
- Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
- Wen et al. *UA-DETRAC: A new benchmark and protocol for multi-object detection and tracking.* Computer Vision and Image Understanding, 2020.
- Yosinski et al. *How transferable are features in deep neural networks?* NeurIPS 2014.
