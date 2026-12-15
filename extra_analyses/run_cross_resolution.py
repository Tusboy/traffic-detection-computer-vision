"""Fine-tuned models tested at the other input size: C0 (seeds 0-2, trained at 640) at 960 px and C3 (trained at 960) at 640 px.

Phase 1 (GPU): the notebook's own evaluate() with yolo_predictor(best.pt, imgsz, None), exactly as the notebook evaluates
the fine-tuned models (raw test frames, ignored-region filter IoA > 0.5 on predictions and GT, conf 0.001, class-agnostic
NMS IoU 0.7, max 300 detections); only imgsz changes. Gate first: C0_default_640 at 640 and C3_default_960 at 960 must
reproduce mAP50, mAP50-95 and AP_small of results/finetune/finetune_results.csv (all + each weather) within 1e-4.
Phase 2 (CPU): the notebook's paired, weather-stratified video bootstrap compare() (1,000 resamples, seed 0), condition
"all", one process per comparison. Difference = B - A.

Run from the project folder: python extra_analyses/run_cross_resolution.py   (about 30 min GPU, then about 1 h CPU)
    --boot-only   skip phase 1 (uses the saved records in results/extra/records/)
Writes results/extra/records/<label>__UA-DETRAC.pkl (same format as results/finetune/records), cross_resolution.csv
(same columns as finetune_results.csv), boot_raw_cross_resolution.json and cross_resolution_ci.csv
(same columns as zeroshot_resolution.csv)."""
import os, sys, json, pickle, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")   # bootstrap workers
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJ = Path.cwd()
EXTRA = PROJ / "results" / "extra"
NEW_REC = EXTRA / "records"
OLD_REC = PROJ / "results" / "finetune" / "records"
CONDS = ["all", "sunny", "cloudy", "rainy", "night"]
GATE = [("C0_default_640", 640), ("C3_default_960", 960)]
NEW = [("C0_default_640", 960), ("C0_default_640_s1", 960), ("C0_default_640_s2", 960), ("C3_default_960", 640)]
JOBS = [  # (contrast, A, B): difference = B - A
    ("a", "C0_default_640", "C0_default_640_at960"),
    ("a", "C0_default_640_s1", "C0_default_640_s1_at960"),
    ("a", "C0_default_640_s2", "C0_default_640_s2_at960"),
    ("b", "C3_default_960_at640", "C3_default_960"),
    ("c", "C0_default_640", "C3_default_960_at640"),
    ("d", "C0_default_640_at960", "C3_default_960"),
    ("d", "C0_default_640_s1_at960", "C3_default_960"),
    ("d", "C0_default_640_s2_at960", "C3_default_960"),
    ("e", "E0_yolov8n_zeroshot_960", "C0_default_640_at960"),
]


def label_at(run, imgsz):
    return f"{run}_at{imgsz}"


def recs(label):
    f = NEW_REC / f"{label}__UA-DETRAC.pkl"
    return pickle.loads((f if f.exists() else OLD_REC / f"{label}__UA-DETRAC.pkl").read_bytes())[1]


def phase1():
    import numpy as np, pandas as pd, torch
    sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_full
    G = load_full()
    samples = G["test_samples"]
    assert len(samples) == 5625
    ev = lambda label, run, imgsz: G["evaluate"](label, G["yolo_predictor"](PROJ / "runs" / "finetune" / run / "weights" / "best.pt",
                                                                             imgsz, None), samples, "UA-DETRAC", ignore=True)
    ref = pd.read_csv(PROJ / "results" / "finetune" / "finetune_results.csv")
    ref = ref[ref.dataset == "UA-DETRAC"].set_index(["label", "condition"])
    times = {}
    # gate: the same code path reproduces the reported numbers
    worst = 0.0
    for run, imgsz in GATE:
        t0 = time.time(); rows, rr = ev(run, run, imgsz); times[f"gate {run} @{imgsz}"] = time.time() - t0
        for r in rows:
            for k in ("mAP50", "mAP50-95", "AP_small"):
                d = abs(r[k] - ref.loc[(run, r["condition"]), k]); worst = max(worst, d)
                print(f"gate {run} @{imgsz} {r['condition']:6} {k:8}: {r[k]:.6f} vs {ref.loc[(run, r['condition']), k]:.6f} (|diff| {d:.1e})")
                if d > 1e-4:
                    raise SystemExit(f"STOP: gate failed for {run} {r['condition']} {k}")
        saved = recs(run)
        same = all(np.array_equal(a["s"], b["s"]) and np.array_equal(a["tp"], b["tp"]) and np.array_equal(a["tp_s"], b["tp_s"])
                   for a, b in zip(rr, saved)) and len(rr) == len(saved)
        print(f"gate {run} @{imgsz}: records identical to the saved ones: {same}")
        torch.cuda.empty_cache()
    print(f"GATE PASSED: largest |diff| over 2 models x 5 conditions x 3 metrics = {worst:.1e}")
    NEW_REC.mkdir(parents=True, exist_ok=True)
    for run, imgsz in NEW:
        label = label_at(run, imgsz); f = NEW_REC / f"{label}__UA-DETRAC.pkl"
        if f.exists():
            print("[skip] records exist:", f.name); continue
        t0 = time.time(); rows, rr = ev(label, run, imgsz); times[label] = time.time() - t0
        f.write_bytes(pickle.dumps((rows, rr)))
        print(f"{label}: {times[label] / 60:.1f} min")
        torch.cuda.empty_cache()
    out = []
    for run, imgsz in NEW:
        rows = pickle.loads((NEW_REC / f"{label_at(run, imgsz)}__UA-DETRAC.pkl").read_bytes())[0]
        out += rows
    d = pd.DataFrame(out)
    cols = pd.read_csv(PROJ / "results" / "finetune" / "finetune_results.csv", nrows=0).columns.tolist()
    d = d[cols].assign(o=lambda x: x.condition.map({c: i for i, c in enumerate(CONDS)})).sort_values(["label", "o"]).drop(columns="o")
    d.to_csv(EXTRA / "cross_resolution.csv", index=False)
    print(d[["label", "condition", "mAP50", "mAP50-95", "AP_small"]].round(4).to_string(index=False))
    for k, v in times.items():
        print(f"time {k}: {v / 60:.1f} min")


def job(j):
    contrast, a, b = j
    os.chdir(PROJ); sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_boot
    G = load_boot()
    ra, rb = recs(a), recs(b)
    t0 = time.time()
    rows = G["compare"](ra, rb, a, b, "UA-DETRAC")
    return [dict(r, contrast=contrast, condition="all", n_videos=len({x["group"] for x in ra}),
                 minutes=round((time.time() - t0) / 60, 1)) for r in rows]


def phase2():
    import pandas as pd
    t0, out = time.time(), []
    with ProcessPoolExecutor(max_workers=len(JOBS)) as ex:
        futs = {ex.submit(job, j): j for j in JOBS}
        for f in as_completed(futs):
            rows = f.result(); out += rows
            print(f"done {futs[f]} in {rows[0]['minutes']} min", flush=True)
            (EXTRA / "boot_raw_cross_resolution.json").write_text(json.dumps(out, default=float, indent=1))
    d = pd.DataFrame(out)
    order = {(c, a, b): i for i, (c, a, b) in enumerate(JOBS)}
    d = d.assign(o=[order[k] for k in zip(d.contrast, d.A, d.B)]).sort_values(["o", "metric"])
    cols = ["condition", "A", "B", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant", "n_videos"]
    d[cols].to_csv(EXTRA / "cross_resolution_ci.csv", index=False)
    pd.set_option("display.width", 250)
    print(d[["contrast"] + cols].round(4).to_string(index=False))
    print(f"bootstrap wall time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    EXTRA.mkdir(parents=True, exist_ok=True)
    if "--boot-only" not in sys.argv:
        phase1()
    phase2()
