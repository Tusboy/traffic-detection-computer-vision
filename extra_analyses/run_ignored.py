"""#4 effect of the ignored-region filter: prediction and GT counts before/after, and mAP with vs without the filter.
Predictions come from the notebook's own yolo_predictor (box protocol); evaluate() is the notebook's evaluator,
fed with a predictor that replays the cached predictions.

Run from the project folder: python extra_analyses/run_ignored.py   (about 10 minutes; needs the GPU)
Writes results/extra/ignored_region_effect.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).parent))
from nbcode import load_full

EXTRA = Path("results/extra"); EXTRA.mkdir(exist_ok=True)
G = load_full()
samples, WEATHER, B = G["test_samples"], G["WEATHER"], G["BATCH_EVAL"]
MODELS = {"E0_yolov8n_zeroshot_640": ("yolov8n.pt", G["VEHICLE_COCO_IDS"]),
          "C2_cctv_640": ("runs/finetune/C2_cctv_640/weights/best.pt", None)}
ref = pd.read_csv("results/finetune/finetune_results.csv")
ref = ref[ref.dataset == "UA-DETRAC"].set_index(["label", "condition"])

count_rows, map_rows = [], []
for label, (w, cls) in MODELS.items():
    run = G["yolo_predictor"](w, 640, cls)
    cache = {}
    for i in range(0, len(samples), B):
        chunk = [s[0] for s in samples[i:i + B]]
        for p, out in zip(chunk, run(chunk)):
            cache[str(p)] = out
    # counts per weather
    agg = {c: np.zeros(8) for c in WEATHER}
    for img_p, lbl_p, cond in samples:
        pb, ps, (h, w_) = cache[str(img_p)]; seq = G["seq_of"](lbl_p)
        kp = G["ioa_ignored"](pb, seq) <= 0.5
        gt = G["load_gt"](lbl_p, w_, h); kg = G["ioa_ignored"](gt, seq) <= 0.5
        hi = (ps >= G["LABEL_CONF"]).numpy()
        agg[cond] += [len(pb), kp.sum(), hi.sum(), (kp & hi).sum(), len(gt), kg.sum(), 0, 0]
    tot = sum(agg.values())
    for c, a in list(agg.items()) + [("all", tot)]:
        count_rows.append(dict(model=label, condition=c,
                               preds_conf001_before=int(a[0]), preds_conf001_after=int(a[1]), pct_preds_conf001_removed=round(100 * (1 - a[1] / a[0]), 1),
                               preds_conf025_before=int(a[2]), preds_conf025_after=int(a[3]), pct_preds_conf025_removed=round(100 * (1 - a[3] / a[2]), 1),
                               gt_before=int(a[4]), gt_after=int(a[5]), pct_gt_removed=round(100 * (1 - a[5] / a[4]), 1)))
    # mAP with and without the filter, through the notebook's evaluate()
    replay = lambda paths: [cache[str(p)] for p in paths]
    for ignore in (True, False):
        rows, _ = G["evaluate"](label, replay, samples, "UA-DETRAC", ignore=ignore)
        for r in rows:
            if ignore:                                           # must reproduce the reported numbers
                rr = ref.loc[(label, r["condition"])]
                assert abs(rr["mAP50-95"] - r["mAP50-95"]) < 1e-3 and abs(rr["AP_small"] - r["AP_small"]) < 1e-3, (label, r["condition"])
            map_rows.append(dict(model=label, condition=r["condition"], ignored_filter="applied (reported)" if ignore else "not applied",
                                 mAP50=r["mAP50"], **{"mAP50-95": r["mAP50-95"]}, AP_small=r["AP_small"]))
    torch.cuda.empty_cache()

cnt, mp = pd.DataFrame(count_rows), pd.DataFrame(map_rows)
wide = mp.pivot_table(index=["model", "condition"], columns="ignored_filter", values=["mAP50-95", "AP_small"]).round(4)
wide.columns = [f"{m} ({f})" for m, f in wide.columns]
out = cnt.merge(wide.reset_index(), on=["model", "condition"])
out.to_csv(EXTRA / "ignored_region_effect.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
