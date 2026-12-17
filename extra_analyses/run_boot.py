"""Sensitivity without MVI_40892, H1 across seeds and zero-shot 960 px vs C0: paired bootstraps with the notebook's own compare(), run in parallel (13 jobs).

Run from the project folder: python extra_analyses/run_boot.py
Writes results/extra/boot_raw.json. CPU only; about 90 minutes with 13 processes. Then run collect.py."""
import os, sys, json, pickle, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
OUTF = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / "results" / "extra" / "boot_raw.json"
REC = PROJ / "results" / "finetune" / "records"
DROP = "MVI_40892"
V8, V8_960, V11 = "E0_yolov8n_zeroshot_640", "E0_yolov8n_zeroshot_960", "E0_yolo11n_zeroshot_640"
C0, C2, C3 = "C0_default_640", "C2_cctv_640", "C3_default_960"

# item labels: "#5" = sensitivity without MVI_40892, "#6" = H1 across seeds, "#7" = zero-shot 960 px vs C0
JOBS = [  # (item, name, A, B, condition or None, drop video?)
    ("#5", "H1 E0 v8n 640 -> C0", V8, C0, None, True),
    ("#5", "C0 -> C2", C0, C2, None, True),
    ("#5", "YOLO11n - YOLOv8n (zero-shot 640)", V8, V11, None, True),
    ("#5", "YOLO11n - YOLOv8n (zero-shot 640)", V8, V11, None, False),
    ("#5", "E0 v8n 960 -> C3", V8_960, C3, None, True),
    ("#5", "C0 -> C3 (night)", C0, C3, "night", True),
    ("#6", "H1 seed 1", V8, "C0_default_640_s1", None, False),
    ("#6", "H1 seed 2", V8, "C0_default_640_s2", None, False),
] + [("#7", f"C0 (640) vs E0 v8n 960 [{w}]", C0, V8_960, None if w == "all" else w, False)
     for w in ("all", "sunny", "cloudy", "rainy", "night")]


def recs(label):
    return pickle.loads((REC / f"{label}__UA-DETRAC.pkl").read_bytes())[1]


def job(j):
    item, name, a, b, cond, drop = j
    os.chdir(PROJ); sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_boot
    G = load_boot()
    keep = lambda r: (cond is None or r["cond"] == cond) and not (drop and r["group"] == DROP)
    ra, rb = [r for r in recs(a) if keep(r)], [r for r in recs(b) if keep(r)]
    t0 = time.time()
    rows = G["compare"](ra, rb, a, b, "UA-DETRAC")
    return [dict(r, item=item, comparison=name, condition=cond or "all", videos="39 (MVI_40892 dropped)" if drop else "40",
                 n_videos=len({x["group"] for x in ra}), minutes=round((time.time() - t0) / 60, 1)) for r in rows]


if __name__ == "__main__":
    OUTF.parent.mkdir(parents=True, exist_ok=True)
    out = []
    with ProcessPoolExecutor(max_workers=len(JOBS)) as ex:
        futs = {ex.submit(job, j): j for j in JOBS}
        for f in as_completed(futs):
            rows = f.result(); out += rows
            print(f"done {futs[f][0]} {futs[f][1]} ({rows[0]['videos']}) in {rows[0]['minutes']} min", flush=True)
            OUTF.write_text(json.dumps(out, default=float, indent=1))
    print("ALL DONE", len(out), "rows")
