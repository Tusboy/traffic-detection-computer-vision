# Vehicle detection in traffic CCTV: YOLOv8n fine-tuned on UA-DETRAC

FCVG101 coursework, application area B (object detection). The project compares COCO-pretrained YOLOv8n and YOLO11n used zero-shot with YOLOv8n fine-tuned on UA-DETRAC in several controlled configurations, and adds classical computer vision and optical flow (Task 3). Every model is scored on the same 5,625 test frames (every 10th frame of the 40 official test videos) with COCO metrics and bootstrap confidence intervals over whole videos.

## Installation

Tested with Python 3.14.3 on Windows 11 with an NVIDIA RTX 4060 Laptop GPU (8 GB).

```
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used, including the CUDA 12.6 build of PyTorch.

## Dataset

UA-DETRAC is not included in this repository: it is about 12 GB and its licence does not allow redistribution.

1. Download the Kaggle dataset `bratjay/ua-detrac-orig` (needs a Kaggle account and API token):
   ```
   kaggle datasets download -d bratjay/ua-detrac-orig -p data/ua-detrac --unzip
   ```
2. The result must be `data/ua-detrac/` containing `DETRAC-Images`, `DETRAC-Train-Annotations-XML` and `DETRAC-Test-Annotations-XML` (the notebooks search inside these folders, so an extra level of nesting is fine).

`zero_shot_baseline.ipynb` is only a Google Colab helper for downloading and checking the dataset on Colab; it is not needed locally.

## Run order

Run everything from this folder.

| Order | File | What it does | Main outputs |
|---|---|---|---|
| 1 | `prepare_test_set.ipynb` | Samples every 10th frame of the 40 test videos, writes YOLO labels and the test frame list | `work/detrac_yolo_eval/samples.csv` |
| 2 | `finetune_yolo_uadetrac.ipynb` | Tasks 1 and 2: dataset analysis, leakage-free split, data pipeline, fine-tuning of all configurations, evaluation with bootstrap CIs, figures, error analysis, inference demo | `runs/finetune/`, `results/finetune/` |
| 3 | `zero_shot_evaluation.ipynb` | Zero-shot baseline: raw-frame vs masked protocol, sensitivity, bootstrap CIs, speed, qualitative figures, class labels | `results/` (zero_shot_*, protocol_comparison, table2, classification_*, ...) |
| 4 | `task3_classical_cv.ipynb` | Task 3: calibration, homography, filtering, frequency domain, gradients, keypoints, optical flow (CPU) | `results/task3/` (figures, `calibration.json`, `A6_matching_stats.csv`) |
| 5 | `live_demo.py` | Live side-by-side demo, zero-shot vs fine-tuned, on unseen video | window, optional MP4 |
| 6 | `extra_analyses/` | Extra checks cited in the report (see `extra_analyses/README.md`), including false-positive types and recall by box size (`run_fp_breakdown.py`, about 15 minutes on the GPU), the fine-tuned models tested at the other input size (`run_cross_resolution.py`, about 30 minutes GPU + 1 hour CPU), and the zero-shot models on grayscale frames (`run_grayscale.py`, about 10 minutes GPU + 1 hour CPU) | `results/extra/` (e.g. `fp_breakdown.csv`, `recall_by_size.csv`, `fp_breakdown.png`, `cross_resolution.csv`, `cross_resolution_ci.csv`, `zeroshot_grayscale.csv`, `zeroshot_grayscale_ci.csv`, `grayscale_example.png`, `records/`) |

**Smoke test first.** Start Jupyter (or VS Code) from a terminal where `FT_SMOKE=1` is set to run a tiny version of `finetune_yolo_uadetrac.ipynb` (2 training videos and 1 validation video, 1 epoch, about 100 test frames) in `work/finetune_smoke/`:
```
$env:FT_SMOKE = "1"; code .
```
For the real run, start again without `FT_SMOKE`. The six core training runs take about 4.3 hours on the RTX 4060.

**Live demo** (needs the dataset for the default test videos, or any video file / webcam):
```
python live_demo.py
python live_demo.py --video my_clip.mp4
python live_demo.py --save demo.mp4 --no-window
```
At the end the demo writes `results/demo/demo_timing.csv` (mean and median ms per frame for each model, per video and overall, plus the first 300 frames of each video, the setting quoted in the report) and `results/demo/demo_figure_counts.csv` (vehicles found by each model at the two frames of the report figure). `--stats-dir` changes where they go.

**Clip from outside UA-DETRAC.** "Bustling Urban Traffic at Busy Intersection", Phát Trương, Pexels, 2026, https://www.pexels.com/video/bustling-urban-traffic-at-busy-intersection-39119259/ (Pexels License). Download the 1920×1080 version and save it as `data/ood/clip.mp4` (the video is not in the repository). Then:
```
python live_demo.py --video data/ood/clip.mp4 --save results/demo/ood_demo.mp4 --no-window --stats-prefix ood --snap-frames 96 192
```
This writes `results/demo/ood_timing.csv`, the side-by-side images `ood_frame_1.png` / `ood_frame_2.png` (frames 96 and 192, about 1/3 and 2/3 of the 288-frame clip, fixed before the run) and their per-class counts in `ood_frame_counts.csv`. Source, licence and clip details are in `results/demo/ood_source.txt`. The clip has no ground truth, so it gives a qualitative comparison only.

## Trained weights

The weights of every run are in this repository at `runs/finetune/<run>/weights/best.pt` (and `last.pt`). The model selected on validation is `C2_cctv_640` (labelled BEST in the code and some figures). Each run's exact training settings are in `runs/finetune/<run>/args.yaml`.

## Other files

- `object_detection_finetuning_YOLO_model.md`: the step-by-step guide the notebooks were built from, with the reasoning behind each choice.
- `architecture_figures.py`: draws the model architecture figures used in the report.
- `make_submission.py`: builds the code ZIP for submission (`submission/code.zip`, at most 5 MB).
- `results/zero_shot_regen/`: a full re-run of `zero_shot_evaluation.ipynb` as a reproducibility check. `comparison_with_original.csv` compares it cell by cell with the original files in `results/`: all restored tables are identical (apart from FPS timing), and the reconstructed class-label tables differ only by one boundary vehicle and ≤ 0.001.
