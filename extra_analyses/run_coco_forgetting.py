"""COCO val2017 vehicle check: the notebook's coco_forgetting(), run unchanged (the notebook has RUN_FORGETTING = False).

coco_forgetting() (code cell 28 of finetune_yolo_uadetrac.ipynb) downloads COCO val2017 into data/coco/ once
(annotations ~240 MB, images ~780 MB; the zips are deleted after extraction) and scores class-agnostic car/bus/truck
boxes (COCO categories 3, 6, 8; crowd boxes are not ground truth, detections more than 50% inside a crowd region are
dropped) with torchmetrics MeanAveragePrecision. Settings as in the UA-DETRAC evaluation: 640 px, conf 0.001,
NMS IoU 0.7, agnostic NMS, up to 300 detections. Models: zero-shot YOLOv8n (COCO classes car/bus/truck = 2, 5, 7) and
every fine-tuned run the function lists whose best.pt exists (C0_default_640; X3 was never trained, so it is skipped).
This script only executes the notebook's own cells (imports, settings, PRE, EXP/pre_of, load_inputs, new_metric and
the function definition) through nbcode.py, then prints the COCO ground-truth counts and the result next to the
UA-DETRAC row of the same model from results/finetune/finetune_results.csv.

Run from the project folder: python extra_analyses/run_coco_forgetting.py   (download, then about 5 to 10 minutes on the GPU)
Writes results/finetune/forgetting_coco.csv (the notebook's own output file)."""
import ast, json, os, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbcode import cells, _only, _no_side_effects

assert os.environ.get("FT_SMOKE") != "1", "unset FT_SMOKE: this check must run on the full COCO val2017 set"
T0 = time.time()
c = cells()
for k, marker in ((1, "from ultralytics import YOLO"), (2, "RUN_FORGETTING ="), (9, "PRE = {"), (15, "def pre_of"),
                  (18, "def load_inputs"), (20, "def new_metric"), (27, "def coco_forgetting")):
    assert marker in c[k], f"code cell {k + 1} no longer defines {marker!r}"
assert "[2, 5, 7]" in c[27] and "VEH = {3, 6, 8}" in c[27], "coco_forgetting() classes changed"

G = {"display": print}
exec(c[1], G)                                   # cell 2: imports (+ environment print, CUDA assert)
exec(_no_side_effects(c[2]), G)                 # cell 3: settings, without mkdir and print
assert G["SMOKE"] is False and G["RUN_OPTIONAL"] is False and G["RUN_FORGETTING"] is False
exec(c[9], G)                                   # cell 10: augmentation policies, CLAHE, PRE
exec(_no_side_effects(c[15]), G)                # cell 16: EXPERIMENTS, EXP, pre_of
exec(_only(c[18], (ast.FunctionDef,)), G)       # cell 19: load_inputs (functions only; no test set)
exec(c[20], G)                                  # cell 21: new_metric, BATCH_EVAL (and the evaluator)
exec(_only(c[27], (ast.FunctionDef,)), G)       # cell 28: coco_forgetting (definition only)
print("SMOKE:", G["SMOKE"], "| OUT:", G["OUT"], "| COCO folder:", G["DATA_ROOT"].parent / "coco")

out = G["coco_forgetting"]()

ann = json.loads((G["DATA_ROOT"].parent / "coco" / "annotations" / "instances_val2017.json").read_text())
names = {3: "car", 6: "bus", 8: "truck"}
gt = Counter(names[a["category_id"]] for a in ann["annotations"] if a["category_id"] in names and not a.get("iscrowd"))
crowd = sum(1 for a in ann["annotations"] if a["category_id"] in names and a.get("iscrowd"))
print(f"\nCOCO val2017 images: {len(ann['images']):,}")
print("car/bus/truck GT boxes (non-crowd):", {k: gt[k] for k in ("car", "bus", "truck")}, f"| total {sum(gt.values()):,}")
print(f"crowd boxes (car/bus/truck): {crowd:,}")

pd = G["pd"]
ua = pd.read_csv(G["OUT"] / "finetune_results.csv")
ua = ua[(ua.dataset == "UA-DETRAC") & (ua.condition == "all")].set_index("label")
pd.set_option("display.width", 200)
print(f"\n{G['OUT'] / 'forgetting_coco.csv'}:")
print(out.round(3).to_string(index=False))
side = [{"model": r.label, "COCO mAP50": r.mAP50, "COCO mAP50-95": r["mAP50-95"], "COCO AP_small": r.AP_small,
         "UA-DETRAC mAP50": ua.loc[r.label, "mAP50"], "UA-DETRAC mAP50-95": ua.loc[r.label, "mAP50-95"],
         "UA-DETRAC AP_small": ua.loc[r.label, "AP_small"]} for _, r in out.iterrows()]
print("\n" + pd.DataFrame(side).round(3).to_string(index=False))
print(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
