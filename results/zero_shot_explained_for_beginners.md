# Off-the-shelf vehicle detectors on Beijing traffic cameras: a beginner's guide to the results

*Sources: the CSV and PNG files in this `results` folder.*

---

## 1. The short answer

We took two small, ready-made detectors, **YOLOv8n** and **YOLO11n**, and tested them on Beijing traffic-camera video **without teaching them anything about traffic cameras first**. A detector does two jobs:

1. **Finding:** it draws a box around each vehicle.
2. **Naming:** it writes a label on the box, such as car, bus or truck.

**Finding works well.** With lenient grading, both models score about **0.88 out of 1** (YOLOv8n 0.875, YOLO11n 0.880). They put a box in roughly the right place for almost every vehicle. Their boxes are often a little loose, though: with strict grading the score falls to about **0.60**. They also struggle with **small, far-away vehicles**, especially **at night**, and they do measurably worse in **rainy** videos.

**Naming is a mixed story.** About **97%** of the vehicles they find get the right label. That sounds excellent, but most vehicles are cars, and cars are easy. For trucks and other unusual vehicles, only **45% (YOLOv8n)** or **52% (YOLO11n)** get the right label.

**The two models are practically tied.** Both are fast enough for live video on a laptop.

---

## 2. What was tested, and how

- **Videos:** the 40 official test videos of **UA-DETRAC**, filmed by cameras mounted high above roads in Beijing. We used every 10th frame, which gives **5,625 pictures**. Each video is tagged with its weather: sunny (8 videos, 1,199 frames), cloudy (11 videos, 1,283 frames), rainy (9 videos, 1,292 frames) and night (12 videos, 1,851 frames).
- **Models:** YOLOv8n and YOLO11n. The "n" means *nano*, the smallest and fastest size. Both models learned from **COCO**, a large collection of everyday photos of 80 kinds of objects (people, dogs, cups, cars, and so on).
- **"Zero-shot":** we used the models exactly as downloaded. Think of a student who learned from a general textbook and then sits a specialist traffic exam without studying for it. These scores are the **starting line** that later training has to beat.
- **"Fair":** each model sees the original, untouched frames. Some parts of each video were never labelled by UA-DETRAC's human annotators, for example distant parking areas. These **"ignored regions"** are drawn in yellow in the figures. *After* the model has run, any box that sits mostly (more than half) inside an ignored region is removed, whether it is the model's box or a box from the answer key. So the model is neither punished nor rewarded for those areas. This is how the official UA-DETRAC evaluation works.

---

## 3. How to read the scores

Picture the model as a student doing a worksheet that says *"Draw a box around every vehicle and write what it is."* The teacher marks it against an **answer key** of boxes drawn by people. These are called **ground truth** and appear **green** in the figures. The model's boxes are **red**.

| Term | Plain meaning |
|---|---|
| **Confidence** | How sure the model is about a box, from 0 to 1. |
| **IoU** (overlap) | How well the student's box matches the key's box: the area the two boxes share, divided by the total area they cover. 1.0 is a perfect match. 0.5 means "clearly the same vehicle, but the edges are sloppy". |
| **Recall** | Of all real vehicles, the share the student found. |
| **Precision** | Of all boxes the student drew, the share that were real vehicles. |
| **AP / mAP** | One grade from 0 to 1 that combines recall and precision. The teacher reads the student's answers from most confident to least confident and checks two things: how quickly the real vehicles get found, and how many wrong boxes slip in along the way. The "m" (mean) means an average over classes. For box finding there is only one class ("vehicle"), so mAP is the same as AP. |
| **mAP50** | A box counts as correct if its IoU is at least 0.5. This is the **lenient teacher**. |
| **mAP75** | A box needs an IoU of at least 0.75. This is the **strict teacher**. |
| **mAP50-95** | The average grade from ten teachers whose strictness ranges from 0.50 to 0.95. This is the **toughest summary** of how tight the boxes are. |
| **AP_small / medium / large** | The grade for vehicles smaller than 32×32 pixels, between 32×32 and 96×96 pixels, and larger than 96×96 pixels (COCO's size rules). These are graded the strict, 50-95 way. |
| **95% confidence interval (CI)** | The range the score would probably fall in if we had filmed a different set of similar videos. We estimated it by randomly re-drawing whole videos 1,000 times and recalculating the score each time. **A difference counts as "real" only if its CI does not include 0.** |
| **Confusion matrix** | A table with one row for what each vehicle *really* was and one column for what the model *called* it. |

Two other words appear in the tables. **"all"** counts every frame equally. **"macro"** averages the four weather scores, so each weather counts the same no matter how many frames it has.

---

## 4. Part 1: Finding and boxing vehicles

Here every vehicle type is merged into one class, "vehicle". A box is correct if it is in the right place, whatever label the model put on it.

### The headline numbers (all 5,625 frames)

| Model | mAP50 [95% CI] | mAP75 | mAP50-95 | AP_small | AP_medium | AP_large |
|---|---|---|---|---|---|---|
| YOLOv8n | 0.875 [0.846, 0.905] | 0.712 | 0.598 | 0.215 | 0.550 | 0.753 |
| YOLO11n | 0.880 [0.849, 0.912] | 0.718 | 0.607 | 0.226 | 0.561 | 0.760 |

### Loose boxes versus tight boxes

The score drops step by step as the teacher gets stricter: **0.875, then 0.712, then 0.598** (YOLOv8n). The model almost always puts a box on the right vehicle, but the edges are often a bit off: slightly too big, too small or shifted. That is fine for counting cars. It matters more for tasks that need precise positions, such as measuring a vehicle's length or estimating its speed. Some of the looseness probably comes from the human answer key itself, because hand-drawn boxes on low-resolution video are not pixel-perfect. Another likely cause is the camera angle. COCO photos are mostly taken at street level, while these cameras look down from above.

### Small, far-away vehicles are the biggest box weakness

Small vehicles score **0.215 / 0.226**, against **0.753 / 0.760** for large ones, so small vehicles score about 3.5 times worse. Weather makes this worse:

- **Night:** AP_small is **0.067 (YOLOv8n)** and **0.079 (YOLO11n)**. A tiny car at night is little more than two headlights.
- **Rain:** AP_small is **0.149 / 0.172**.

The overall night score (mAP50 0.899 / 0.903) hides this weakness. `dataset_stats.csv` shows why: only **2.2%** of night vehicles are small (370 of 16,980 labelled boxes), compared with 8.1–9.2% in the other weathers. The night videos simply contain few small vehicles. Because 370 is a small number, the exact night AP_small value is fragile. The direction of the result is clear, though.

### Weather

| Weather | YOLOv8n mAP50 [CI] | YOLO11n mAP50 [CI] | Labelled vehicles per frame |
|---|---|---|---|
| Sunny | 0.927 [0.887, 0.965] | 0.929 [0.890, 0.966] | 6.9 |
| Cloudy | 0.887 [0.841, 0.935] | 0.894 [0.846, 0.940] | 16.5 |
| Rainy | 0.829 [0.786, 0.885] | 0.831 [0.779, 0.902] | 17.1 |
| Night | 0.899 [0.830, 0.952] | 0.903 [0.839, 0.954] | 9.2 |

- **The rain gap is real.** Rainy minus sunny is **−0.097 [−0.166, −0.029]** for YOLOv8n and **−0.098 [−0.175, −0.017]** for YOLO11n. Neither CI includes 0. Rainy videos cost about 10 points.
- **The night gap is not proven at mAP50.** Night minus sunny is **−0.028 [−0.111, 0.038]** and **−0.026 [−0.104, 0.038]**. Both CIs include 0, so the true difference could be zero.
- With strict grading, even the rain gap is no longer proven: the mAP50-95 gap is **−0.073 [−0.166, 0.020]** for YOLOv8n. Each weather has only 8–12 videos, so the intervals are wide.
- **Careful:** we know rainy *videos* are harder, but not that *rain itself* is the cause. The rainy videos are also more crowded (17.1 vehicles per frame against 6.9 in sunny) and were filmed at different spots. Rain is a likely cause, but it is not proven.

![](zero_shot_map50.png)

*In this chart, blue bars are YOLOv8n and orange bars are YOLO11n. The black whiskers show the 95% CIs. The rainy bars are the lowest. The whiskers overlap a lot, which is why only the rain gap passes the "real" test.*

### YOLOv8n versus YOLO11n

YOLO11n minus YOLOv8n, over all frames:

- **mAP50:** +0.005 [−0.002, 0.011]. **Not real.**
- **mAP50-95:** +0.009 [0.004, 0.014]. **Real but tiny**, less than one point out of 100. YOLO11n draws very slightly tighter boxes.

In practice, the two models are tied at finding vehicles.

### What the extra checks add (`sensitivity_results.csv`, `protocol_comparison.csv`)

- **Not counting motorcycles:** if the model's motorcycle boxes are left out, mAP50 rises a little: 0.875 → 0.882 (YOLOv8n) and 0.880 → 0.885 (YOLO11n). UA-DETRAC does not label motorbikes, so a correct box around a scooter counts as a *mistake*. If every one of COCO's 80 classes counts as a vehicle guess, mAP50 falls to **0.822** for both models, presumably because boxes on people and other objects become false alarms.
- **Bigger input pictures (960 px instead of 640 px):** shrinking a frame to 640 px throws away detail that small vehicles need. At 960 px, mAP50 rises to **0.899 / 0.906** and AP_small rises to **0.288 / 0.311** (from 0.215 / 0.226). For YOLO11n, night AP_small almost doubles, from 0.079 to 0.149, and rainy AP_small goes from 0.172 to 0.308. The price is speed, which was not measured at 960 px.
- **The old "masked" protocol**, which edited the ignored regions out of the frames *before* the model looked, scored about 0.11 lower: mAP50 **0.767 / 0.770**. The likely reason is that the edited patches make unnatural pictures and cut through vehicles at their edges. The lesson is that evaluation choices alone can move a score by 11 points, which is why the fair, official-style protocol is used.

### What to look for in the example pictures

![](qualitative_yolov8n.png)
![](qualitative_yolo11n.png)

In these pictures, green is the answer key, red is the model and yellow is an ignored region. Look for four things:

- **Matching pairs.** Nearly every green box has a red partner, and their edges are close but rarely identical. This matches the gap between mAP50 and mAP50-95.
- **Red boxes with no green partner around scooter and motorbike riders**, for example the left cloudy frame and YOLOv8n's right night frame. These are the "mistakes" that are not really mistakes.
- **Long bendy buses, crowded clusters and vehicles cut off at the picture edge.** This is where red and green disagree most.
- **The two figures look almost the same**, just as the numbers say.

![](gt_check_detrac.png)

*`gt_check_detrac.png` shows only the answer key, as a check that it lines up with the video. Notice that people and motorbikes are never boxed, and the dense, distant traffic sits inside the yellow ignored regions.*

---

## 5. Part 2: Naming vehicles

UA-DETRAC and COCO use different vehicle lists, so the labels were matched up like this: **car → car, bus → bus, "others" (trucks and other large vehicles) → truck**. COCO has no "van" class, so **vans are not scored**. The confusion matrix still shows what vans got called.

### Grade when both the box *and* the label must be right (class-aware AP)

| COCO class | YOLOv8n AP50 | YOLOv8n AP50-95 | YOLO11n AP50 | YOLO11n AP50-95 |
|---|---|---|---|---|
| car | 0.867 | 0.586 | 0.873 | 0.597 |
| bus | 0.878 | 0.637 | 0.856 | 0.626 |
| truck (= UA-DETRAC "others") | **0.511** | **0.387** | **0.481** | **0.375** |
| mean of the three | 0.752 | 0.537 | 0.737 | 0.533 |

Cars and buses score almost as well as in box-only grading (0.875 / 0.880). **Trucks fall to about 0.5.** Nearly all of the drop in the mean, from 0.875 to 0.752, comes from trucks.

### Label accuracy: why 97% and 80% are both true

Label accuracy uses only vehicles the model **found** at the everyday confidence cutoff of 0.25.

| | YOLOv8n | YOLO11n |
|---|---|---|
| Overall | **97.3%** [96.5, 98.1] | **97.4%** [96.4, 98.2] |
| Cars | 99.3% | 99.5% |
| Buses | 95.4% | 92.9% |
| Others (trucks etc.) | **44.8%** | **52.0%** |
| **Balanced** (average of the three) | **79.8%** | **81.5%** |

The overall figure is mostly a *car* score. YOLOv8n found 48,559 vehicles. Of those, 41,345 were cars (41,345 ÷ 48,559 ≈ 85%) and only 1,410 were "others" (≈ 2.9%). Think of a test with 85 easy questions and 3 hard ones: you can get every hard question wrong and still score about 97%. The balanced score gives each class one equal vote: (99.3 + 95.4 + 44.8) ÷ 3 ≈ 79.8%.

### The confusion matrix, row by row

![](classification_confusion.png)

YOLOv8n counts are shown below; YOLO11n results are in the text. "Missed" means the vehicle got no box with confidence of at least 0.25.

| True type (total) | called car | motorcycle | bus | truck | missed |
|---|---|---|---|---|---|
| car (51,311) | **41,075** (80%) | 2 | 53 | 215 | 9,966 (19%) |
| bus (6,517) | 130 | 1 | **5,537** (85%) | 136 | 713 (11%) |
| van (3,489) | 2,084 (60%) | 0 | 113 | 351 | 941 (27%) |
| others (1,625) | 579 (36%) | 1 | 199 (12%) | **631** (39%) | 215 (13%) |

- **Cars:** the problem is *finding* them, not *naming* them. Only 270 cars (53 + 215 + 2) were found but given the wrong name. 9,966 cars (19%) were missed (10,275, or 20%, for YOLO11n). Many of these are probably the small, far-away cars from Part 1.
- **Buses:** 85% were found and named correctly. YOLO11n did noticeably worse here: 78% correct, 16% missed (1,069), and 176 called car plus 210 called truck. This matches its lower bus AP (0.856 against 0.878). No CI was computed for this per-class difference, so treat it as a hint.
- **Vans (not scored):** of the 2,548 vans found (3,489 − 941), **82% were called car** (2,084 ÷ 2,548), 14% truck and 4% bus. That is reasonable: by COCO's rules, a passenger van most likely counts as a car. Vans also have the highest miss rate, **27%**. One possible reason is that a model torn between "car" and "truck" gives a low score to both, so neither reaches 0.25. That is a guess, not something we tested.
- **Others (trucks etc.):** these are rarely missed (13%), so finding them is not the problem. Naming them is. **Out of every 10 "others" that YOLOv8n finds, about 4–5 are called truck, about 4 are called car and 1–2 are called bus** (631, 579 and 199 out of 1,410). YOLO11n gets about 5 in 10 right: 742 truck, 465 car and 219 bus out of 1,426.
- **Overall misses:** 9,966 + 713 + 941 + 215 = 11,835 of 62,942 vehicles, or **about 1 in 5 (18.8%)**, get no confident box from YOLOv8n. For YOLO11n the figure is 12,534 (19.9%). The mAP scores still give credit for lower-confidence finds; this "missed" count does not.

### Which weather hurts labels most?

Rain does. Label accuracy is **94.5% / 94.8%** in rainy videos, against 99.1% sunny, 98.6% / 98.5% night and 98.0% / 98.1% cloudy. Night labels are surprisingly fine. These numbers are car-dominated and have no CIs. The mix of vehicle types may also differ between weathers, so part of the rainy dip could come from *which* vehicles appear rather than from the rain itself.

### Why trucks and "others" are the weak spot

The following are **likely** explanations, not proven ones:

1. **Different dictionaries.** UA-DETRAC's "others" is a grab-bag of trucks and other large or unusual vehicles. COCO's idea of "truck", learned from everyday photos, does not cover all of them. Light pickup-style vehicles can reasonably look like a "car". Big boxy vehicles can look like a "bus". So the model is often answering a slightly different question, not simply getting it wrong.
2. **Rarity.** "Others" make up only 2.6% of the vehicles here (1,625 of 62,942). Trucks are also far less common than cars in COCO's photos, so the model has had less practice with them.
3. **Viewpoint.** From high above, a truck's cargo box and a bus roof can look alike, and COCO photos rarely show vehicles from this angle.

---

## 6. Speed

Speed was measured on an idle laptop (RTX 4060 Laptop GPU and Ryzen 9 7945HX CPU, one frame at a time, 640 px). The numbers are in `results/fps_results.csv`.

| Model | GPU | CPU |
|---|---|---|
| YOLOv8n | 7.4 ms per frame (135 FPS) | 20.2 ms (49 FPS) |
| YOLO11n | 9.0 ms (111 FPS) | 21.1 ms (47 FPS) |

Laptop timings move around from run to run, because of power settings, heat and background apps. Earlier clean runs of the same code measured 6.1–6.3 ms on the GPU and 12.9–15.1 ms on the CPU for YOLOv8n. So read these as "roughly 110–165 FPS on the GPU and 47–78 FPS on the CPU", not as exact values.

Traffic cameras usually record 25–30 frames per second, and UA-DETRAC was filmed at 25. Both models therefore run **faster than real time**, even on the CPU. On paper, one laptop GPU could keep up with about 5 cameras (135 ÷ 25 ≈ 5.4) running YOLOv8n. In practice that number would be lower, because a real system also has to decode the video, track vehicles and save results. YOLOv8n is a little faster than YOLO11n on both GPU and CPU. Running at 960 px would be slower, since it processes about 2.25 times as many pixels; we have no clean measurement of that. This laptop CPU is high-end, so a cheap roadside box would be much slower.

---

## 7. Strengths and weaknesses at a glance

| Strengths | Weaknesses |
|---|---|
| Finds most vehicles (mAP50 0.875 / 0.880) | Loose box edges (mAP50-95 only 0.598 / 0.607) |
| Big vehicles boxed well (AP_large ≈ 0.75) | Small, far vehicles (AP_small 0.215 / 0.226; night 0.067 / 0.079) |
| Cars named correctly 99%+ of the time | Trucks/"others" named correctly only 45–52% of the time; truck AP ≈ 0.5 |
| Buses named correctly 93–95% of the time | About 1 in 5 vehicles missed at the everyday 0.25 cutoff |
| Night overall score not measurably worse than sunny | Rainy videos about 10 mAP50 points worse (a real gap) |
| Very fast: about 110–135 FPS on GPU, about 47–49 FPS on CPU | "Boxes" motorbikes, which UA-DETRAC does not label (counted as false alarms) |
| No training needed | Cannot say "van" at all |

---

## 8. What this means for the next step: fine-tuning

The next step is to train these models further on UA-DETRAC's 60 training videos, so they learn this camera angle, these vehicles and UA-DETRAC's own labels. Training should fix:

- **Naming:** the model will learn UA-DETRAC's own classes, including "van" and "others". **Watch:** truck/"others" AP (now 0.511 / 0.481), the **balanced** accuracy (79.8% / 81.5%) rather than the flattering 97%, and the "others" row of the confusion matrix.
- **Small and night vehicles.** **Watch:** AP_small (0.215 / 0.226) and night AP_small (0.067 / 0.079). Also consider 960 px input, which already helped a lot without any training.
- **Tightness.** **Watch:** mAP75 (0.712 / 0.718) and mAP50-95 (0.598 / 0.607). Training teaches the model how *this* answer key draws boxes.
- **Misses:** the "missed" column (about 19–20% at confidence 0.25).
- **Rain:** whether the rain gap (−0.097) shrinks.
- **Motorbike false alarms** should disappear once the model only knows UA-DETRAC's classes.

Keep everything else the same: the same 40 test videos, the same fair protocol, and CIs on the *difference* between fine-tuned and zero-shot. Never test on the training videos. Measure speed again on an idle machine.

---

## 9. Honest caveats

- **Vans are not scored for labels**, because COCO has no van class.
- **Label accuracy only covers confident finds** (confidence of at least 0.25). Vehicles the model missed or was unsure about are not part of it.
- **Per-weather CIs are wide**, because each weather has only 8–12 videos. Small differences between weathers cannot be trusted. Per-class and per-weather label accuracies have no CIs at all.
- **Rainy and night videos differ in more than weather:** they come from different places with different traffic. A gap does not prove the weather caused it.
- **One dataset, one city:** Beijing, one camera style. The results may not carry over to other countries or camera heights.
- **Speed comes from one powerful laptop**, varies between runs, and covers the model only, not a full video system.
- **The truck AP might be pulled down a little** by vans that the model called "truck". This depends on how unscored vans were handled inside the AP calculation.

---

## 10. If your professor asks…

**"Label accuracy is 97%. Why do you say naming is weak?"**
Because 85% of the found vehicles are cars, which the model names correctly 99% of the time. For trucks/"others" the figure is 45–52%. The balanced accuracy, which gives each class an equal vote, is about 80%.

**"Is YOLO11n better than YOLOv8n?"**
Not in any way that matters. The mAP50 difference is +0.005 [−0.002, 0.011], which is not real. The mAP50-95 difference is +0.009 [0.004, 0.014], which is real but under one point. YOLO11n names "others" a bit better (52% against 45%) but buses a bit worse (93% against 95%). YOLOv8n is slightly faster on the GPU.

**"Is night harder than daytime?"**
Not measurably at mAP50: the gap is −0.03 with a CI that includes 0. But small vehicles at night are very hard (AP_small 0.07–0.08). The overall night score hides this because only 2.2% of night vehicles are small.

**"Why use confidence 0.001 for mAP but 0.25 for label accuracy?"**
mAP grades the whole ranked list of guesses, so it needs almost all of them, which is why the cutoff is 0.001. Label accuracy asks "what would a real system report?", and 0.25 is the usual everyday cutoff.

**"Recall@300 is about 0.69, but mAP50 is 0.88. Isn't that a contradiction?"**
No. That recall figure is graded the strict way, averaged over overlap levels from 0.50 to 0.95, like mAP50-95. A lenient (0.5) recall could not be lower than mAP50.

**"Why not just black out the ignored regions before running the model?"**
We tried that (the old "masked" protocol), and scores fell by about 0.11. Editing the images changes what the model sees. The fair protocol leaves the frames untouched and only filters the boxes afterwards, as the official evaluation does.
