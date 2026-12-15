# Extra analyses for the report (results/extra/)

These scripts produce every file in `results/extra/`. They do not contain their own copies of the evaluation code: `nbcode.py` executes the relevant cells of `finetune_yolo_uadetrac.ipynb`, so the matching, AP and bootstrap functions (`evaluate`, `prep`, `ap_from`, `compare`) are exactly the notebook's. They read the cached evaluation records in `results/finetune/records/` and never change existing files in `results/finetune/`.

Run every script **from the project folder** (where the notebook is). The UA-DETRAC dataset must be in `data/ua-detrac/` (not in the repository; see `.gitignore`).

| Order | Script | Output in `results/extra/` | Time |
|---|---|---|---|
| 1 | `python extra_analyses/run_counts.py` | `small_box_counts.csv` (#3), `MVI_40892_profile.csv` | a few minutes, CPU |
| 2 | `python extra_analyses/run_ignored.py` | `ignored_region_effect.csv` (#4) | about 10 minutes, needs the GPU |
| 3 | `python extra_analyses/run_boot.py` | `boot_raw.json` (all bootstrap rows for #5 to #7) | about 90 minutes, 13 CPU processes |
| 4 | `python extra_analyses/collect.py` | `sensitivity_drop_MVI_40892.csv` (#5), `h1_seeds.csv` (#6), `e0_960_vs_c0.csv` (#7) | seconds |
| 5 | `python extra_analyses/run_resolution.py` | `zeroshot_resolution.csv`, `boot_raw_resolution.json` (zero-shot 640 vs 960 px) | about 1 to 1.5 hours, 10 CPU processes |
| 6 | `python extra_analyses/run_empty_frames.py` | `empty_frames.csv` (training/validation frames with no box left) | seconds |
| 7 | `python extra_analyses/run_fp_breakdown.py` | `fp_breakdown.csv`, `recall_by_size.csv`, `fp_breakdown.png` (false-positive types and recall by size) | about 15 minutes, needs the GPU |
| 8 | `python extra_analyses/run_cross_resolution.py` | `records/<run>_at960__UA-DETRAC.pkl`, `records/C3_default_960_at640__UA-DETRAC.pkl`, `cross_resolution.csv`, `boot_raw_cross_resolution.json`, `cross_resolution_ci.csv` (fine-tuned models tested at the other input size) | about 30 minutes on the GPU, then about 1 hour, 9 CPU processes (`--boot-only` skips the GPU part) |

`boot_raw.json` is committed, so step 4 can rebuild the #5 to #7 tables without repeating the 90-minute bootstrap.

## What each analysis measures

- **#3** Number of ground-truth boxes that are actually scored on the test set after the ignored-region filter, and how many are small (area at most 32 x 32 px), per weather. Given for the box protocol (vans included: the AP_small denominator of every bootstrap) and for the 3-class label protocol (van ground truth removed).
- **#4** For zero-shot YOLOv8n 640 and BEST (C2): predictions and ground truth before and after the ignored-region filter (IoA > 0.5 removed), at confidence 0.001 and 0.25, and mAP50-95 / AP_small with and without the filter. The run with the filter reproduces the reported numbers (checked in the script).
- **#5** The main paired comparisons recomputed without test video MVI_40892 (rainy; 24.3% of all scored small boxes), next to the 40-video results, with a flag where the significance changes.
- **#6** The H1 comparison (zero-shot YOLOv8n 640 vs fine-tuned C0) for C0 seeds 1 and 2, with seed 0 from `results/finetune/comparisons.csv` and the mean and SD of the three seeds.
- **#7** Zero-shot YOLOv8n at 960 px vs fine-tuned C0 at 640 px, overall and per weather.
- **Resolution** Zero-shot YOLOv8n and YOLO11n at 960 px vs the same model at 640 px, overall and per weather (difference = 960 − 640).
- **Empty frames** Converted training and validation frames whose label file is empty after the ignored-region filter (needs `work/detrac_train_yolo/`).
- **False positives and recall by size** For C2 (BEST), zero-shot YOLOv8n 640 and C0 (seed 0), at confidence 0.25 on the test set after the ignored-region filter: predictions are matched to ground truth with the notebook's `greedy_match` (IoU at least 0.5, each ground-truth box once, highest score first). Each unmatched prediction is a *duplicate* (IoU at least 0.5 with a box already taken), a *localisation* error (best IoU 0.1 to 0.5) or *background* (best IoU below 0.1). Split by weather and by size of the predicted box (small at most 32^2, medium at most 96^2, large above, on the 960 x 540 frame); recall is split by size of the ground-truth box. The saved match records hold no box coordinates, so the script recomputes the predictions with the notebook's `yolo_predictor` and first checks that `match_records` on them reproduces every saved record exactly. It also checks its counts against `ignored_region_effect.csv`, `small_box_counts.csv` and the label pairs behind `results/finetune/error_breakdown.csv`. `--plot-only` redraws the figure from the CSV.
- **Cross-resolution** The fine-tuned models tested at the input size they were not trained at: C0 (seeds 0, 1, 2; trained at 640 px) tested at 960 px and C3 (trained at 960 px) tested at 640 px. Same `evaluate()` and `yolo_predictor()` as the notebook; only `imgsz` changes. A gate first re-evaluates C0 at 640 and C3 at 960 through the same code and requires mAP50, mAP50-95 and AP_small to match `results/finetune/finetune_results.csv` within 1e-4. The new records go to `results/extra/records/` (same format as `results/finetune/records/`), the metrics to `cross_resolution.csv` (same columns as `finetune_results.csv`). `cross_resolution_ci.csv` has the paired bootstrap (condition all, difference = B − A) for: test resolution (C0 seeds 640 → 960; C3 640 → 960), training resolution at the same test size (C0 → C3 at 640; C0 seeds → C3 at 960) and fine-tuning at 960 (zero-shot YOLOv8n 960 → C0 at 960).

## Protocol

#4 to #7 use the notebook's box protocol, the one behind every confidence interval in the report: class-agnostic NMS, confidence 0.001, up to 300 detections, vans counted as vehicles, ignored-region filter (keep IoA at most 0.5) on predictions and ground truth, small = area at most 32^2, paired bootstrap over whole videos stratified by weather, 1,000 resamples, seed 0. In `ap_from`, mAP50-95 counts the top 100 detections per image; mAP50 and AP_small count up to 300.
