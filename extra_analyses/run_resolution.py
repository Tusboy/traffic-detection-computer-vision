"""Zero-shot resolution effect (640 -> 960 px) for YOLOv8n and YOLO11n, with the notebook's own paired bootstrap.

Run from the project folder: python extra_analyses/run_resolution.py
CPU only; 10 comparisons in parallel processes, about 1-1.5 hours.
Writes results/extra/boot_raw_resolution.json and results/extra/zeroshot_resolution.csv
(same columns as e0_960_vs_c0.csv). Difference = B - A = 960 px - 640 px.
"""
import os, sys, json, pickle, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
EXTRA = PROJ / "results" / "extra"
REC = PROJ / "results" / "finetune" / "records"
PAIRS = [("E0_yolov8n_zeroshot_640", "E0_yolov8n_zeroshot_960"), ("E0_yolo11n_zeroshot_640", "E0_yolo11n_zeroshot_960")]
CONDS = ["all", "sunny", "cloudy", "rainy", "night"]
JOBS = [(a, b, c) for a, b in PAIRS for c in CONDS]


def recs(label):
    return pickle.loads((REC / f"{label}__UA-DETRAC.pkl").read_bytes())[1]


def job(j):
    a, b, cond = j
    os.chdir(PROJ); sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_boot
    G = load_boot()
    keep = lambda r: cond == "all" or r["cond"] == cond                  # per weather: as in notebook cell 27
    ra, rb = [r for r in recs(a) if keep(r)], [r for r in recs(b) if keep(r)]
    t0 = time.time()
    rows = G["compare"](ra, rb, a, b, "UA-DETRAC")
    return [dict(r, condition=cond, n_videos=len({x["group"] for x in ra}), minutes=round((time.time() - t0) / 60, 1)) for r in rows]


if __name__ == "__main__":
    import pandas as pd
    EXTRA.mkdir(parents=True, exist_ok=True)
    out = []
    with ProcessPoolExecutor(max_workers=len(JOBS)) as ex:
        futs = {ex.submit(job, j): j for j in JOBS}
        for f in as_completed(futs):
            rows = f.result(); out += rows
            print(f"done {futs[f]} in {rows[0]['minutes']} min", flush=True)
            (EXTRA / "boot_raw_resolution.json").write_text(json.dumps(out, default=float, indent=1))
    d = pd.DataFrame(out)
    d = d.assign(o=d.condition.map({c: i for i, c in enumerate(CONDS)})).sort_values(["A", "o", "metric"])
    cols = ["condition", "A", "B", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant", "n_videos"]
    d[cols].to_csv(EXTRA / "zeroshot_resolution.csv", index=False)
    print(d[cols].round(3).to_string(index=False))
