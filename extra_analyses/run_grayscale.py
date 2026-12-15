"""Zero-shot YOLOv8n / YOLO11n (640 px, COCO vehicle classes) on grayscale versions of the UA-DETRAC test frames.

The notebook's yolo_predictor already has a preprocessing hook (pre=, made for the C4 CLAHE run): with pre set, each
frame is read with cv2.imread (BGR) and pre(frame) is passed to the model. Grayscale = cv2.COLOR_BGR2GRAY, stacked back
to 3 identical channels. Everything else is the notebook's zero-shot evaluation: evaluate() with conf 0.001,
class-agnostic NMS IoU 0.7, max 300 detections, ignored-region filter (IoA > 0.5 removed) on predictions and GT.

Phase 1 (GPU). Gate: E0 YOLOv8n 640 with an identity pre (same array code path) must reproduce mAP50, mAP50-95 and
AP_small of results/finetune/finetune_results.csv (all + each weather) within 1e-4. Then the two grayscale evaluations.
Figure (GPU): first test frame of MVI_40892 (rainy) and of MVI_40761 (night), RGB vs grayscale input, YOLOv8n
detections at conf >= 0.25 after the ignored-region filter.
Phase 2 (CPU): the notebook's paired, weather-stratified video bootstrap compare() (1,000 resamples, seed 0),
RGB (A) -> grayscale (B), per model, for all / sunny / cloudy / rainy / night; one process per comparison.

Run from the project folder: python extra_analyses/run_grayscale.py   (about 10 min GPU, then about 1 h CPU)
    --boot-only     skip the GPU part (uses the saved records in results/extra/records/)
    --figure-only   only redraw the figure
Writes results/extra/records/<label>__UA-DETRAC.pkl, zeroshot_grayscale.csv (columns of finetune_results.csv),
boot_raw_grayscale.json, zeroshot_grayscale_ci.csv (columns of zeroshot_resolution.csv) and grayscale_example.png.
Note: ms_per_img_eval of the grayscale runs includes reading and converting each frame in Python."""
import os, sys, json, pickle, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")   # bootstrap workers
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJ = Path.cwd()
EXTRA = PROJ / "results" / "extra"
NEW_REC = EXTRA / "records"
OLD_REC = PROJ / "results" / "finetune" / "records"
CONDS = ["all", "sunny", "cloudy", "rainy", "night"]
MODELS = {"E0_yolov8n_zeroshot_640": "yolov8n.pt", "E0_yolo11n_zeroshot_640": "yolo11n.pt"}
FIG_VIDEOS = [("MVI_40892", "rainy"), ("MVI_40761", "night")]
JOBS = [(a, f"{a}_gray", c) for a in MODELS for c in CONDS]


def gray(bgr):
    import cv2
    return cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def identity(bgr):
    return bgr


def recs(label):
    f = NEW_REC / f"{label}__UA-DETRAC.pkl"
    return pickle.loads((f if f.exists() else OLD_REC / f"{label}__UA-DETRAC.pkl").read_bytes())[1]


def load_nb():
    sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_full
    return load_full()


def phase1(G):
    import numpy as np, pandas as pd, torch
    samples = G["test_samples"]
    assert len(samples) == 5625
    ev = lambda label, w, pre: G["evaluate"](label, G["yolo_predictor"](PROJ / w, 640, G["VEHICLE_COCO_IDS"], pre),
                                             samples, "UA-DETRAC", ignore=True)
    ref = pd.read_csv(PROJ / "results" / "finetune" / "finetune_results.csv")
    ref = ref[ref.dataset == "UA-DETRAC"].set_index(["label", "condition"])
    times, worst, base = {}, 0.0, "E0_yolov8n_zeroshot_640"
    t0 = time.time(); rows, rr = ev(base, MODELS[base], identity); times["gate (identity pre)"] = time.time() - t0
    for r in rows:
        for k in ("mAP50", "mAP50-95", "AP_small"):
            d = abs(r[k] - ref.loc[(base, r["condition"]), k]); worst = max(worst, d)
            print(f"gate {r['condition']:6} {k:8}: {r[k]:.6f} vs {ref.loc[(base, r['condition']), k]:.6f} (|diff| {d:.1e})")
            if d > 1e-4:
                raise SystemExit(f"STOP: gate failed for {r['condition']} {k}")
    saved = recs(base)
    same = len(rr) == len(saved) and all(np.array_equal(a["s"], b["s"]) and np.array_equal(a["tp"], b["tp"])
                                         and np.array_equal(a["tp_s"], b["tp_s"]) for a, b in zip(rr, saved))
    print(f"gate: records identical to the saved ones: {same}")
    print(f"GATE PASSED: largest |diff| over 5 conditions x 3 metrics = {worst:.1e}")
    torch.cuda.empty_cache()
    NEW_REC.mkdir(parents=True, exist_ok=True)
    for a, w in MODELS.items():
        label = f"{a}_gray"; f = NEW_REC / f"{label}__UA-DETRAC.pkl"
        if f.exists():
            print("[skip] records exist:", f.name); continue
        t0 = time.time(); rows, rr = ev(label, w, gray); times[label] = time.time() - t0
        f.write_bytes(pickle.dumps((rows, rr)))
        torch.cuda.empty_cache()
    out = []
    for a in MODELS:
        out += pickle.loads((NEW_REC / f"{a}_gray__UA-DETRAC.pkl").read_bytes())[0]
    cols = pd.read_csv(PROJ / "results" / "finetune" / "finetune_results.csv", nrows=0).columns.tolist()
    d = pd.DataFrame(out)[cols]
    d = d.assign(o=d.condition.map({c: i for i, c in enumerate(CONDS)})).sort_values(["label", "o"]).drop(columns="o")
    d.to_csv(EXTRA / "zeroshot_grayscale.csv", index=False)
    print(d[["label", "condition", "mAP50", "mAP50-95", "AP_small"]].round(4).to_string(index=False))
    for k, v in times.items():
        print(f"time {k}: {v / 60:.1f} min")


def figure(G):
    import cv2, numpy as np, torch
    t0 = time.time()
    run = {name: G["yolo_predictor"](PROJ / MODELS["E0_yolov8n_zeroshot_640"], 640, G["VEHICLE_COCO_IDS"], pre)
           for name, pre in (("RGB", identity), ("grayscale", gray))}
    panels = []                                                        # (title, image, boxes)
    for seq, cond in FIG_VIDEOS:
        img_p, lbl_p, c = next(s for s in G["test_samples"] if G["seq_of"](s[1]) == seq)
        assert c == cond
        frame_no = int(Path(lbl_p).stem.rsplit("_", 1)[1])
        bgr = cv2.imread(str(img_p))
        for name, pre in (("RGB", identity), ("grayscale", gray)):
            pb, ps, _ = run[name]([img_p])[0]
            k = (ps >= G["LABEL_CONF"]) & torch.from_numpy(G["ioa_ignored"](pb, seq) <= 0.5)
            panels.append((f"{seq} frame {frame_no} ({cond}) | {name} input | {int(k.sum())} detections",
                           pre(bgr.copy()), pb[k].numpy()))
    print("figure frames:", [p[0] for p in panels])
    for pw in (800, 720, 640, 560, 480):                               # largest panel width that keeps the PNG < 1 MB (10^6 bytes)
        s = pw / panels[0][1].shape[1]; tiles = []
        for title, img, boxes in panels:
            im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for x1, y1, x2, y2 in (boxes * s).astype(int):
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 255), 2)
            head = np.full((34, im.shape[1], 3), 255, np.uint8)
            cv2.putText(head, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * pw / 800, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(np.vstack([head, im]))
        gap = lambda h: np.full((h, 8, 3), 255, np.uint8)
        rows = [np.hstack([tiles[i], gap(tiles[i].shape[0]), tiles[i + 1]]) for i in (0, 2)]
        grid = np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
        out = EXTRA / "grayscale_example.png"
        cv2.imwrite(str(out), grid)
        nbytes = out.stat().st_size
        if nbytes < 1_000_000:
            break
    assert grid.shape[1] <= 1600 and nbytes < 1_000_000
    print(f"wrote {out}: {grid.shape[1]}x{grid.shape[0]} px, panel width {pw}, {nbytes:,} bytes, {time.time() - t0:.0f} s")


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


def phase2():
    import pandas as pd
    t0, out = time.time(), []
    with ProcessPoolExecutor(max_workers=len(JOBS)) as ex:
        futs = {ex.submit(job, j): j for j in JOBS}
        for f in as_completed(futs):
            rows = f.result(); out += rows
            print(f"done {futs[f]} in {rows[0]['minutes']} min", flush=True)
            (EXTRA / "boot_raw_grayscale.json").write_text(json.dumps(out, default=float, indent=1))
    d = pd.DataFrame(out)
    d = d.assign(o=d.condition.map({c: i for i, c in enumerate(CONDS)})).sort_values(["A", "o", "metric"])
    cols = ["condition", "A", "B", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant", "n_videos"]
    d[cols].to_csv(EXTRA / "zeroshot_grayscale_ci.csv", index=False)
    pd.set_option("display.width", 250)
    print(d[cols].round(4).to_string(index=False))
    print(f"bootstrap wall time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    EXTRA.mkdir(parents=True, exist_ok=True)
    if "--figure-only" in sys.argv:
        figure(load_nb())
    else:
        if "--boot-only" not in sys.argv:
            G = load_nb()
            phase1(G)
            figure(G)
            del G
        phase2()
