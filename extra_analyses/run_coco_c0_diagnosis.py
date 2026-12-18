"""Why the fine-tuned C0 scores so low on COCO val2017 (forgetting_coco.csv: mAP50 0.016 vs 0.596 for zero-shot E0).

Hypothesis: C0 (4 classes car/bus/van/others, run with classes=None, so every detection counts as a vehicle) loses
its mAP mainly through false positives on the COCO images that contain no car/bus/truck, not through missed vehicles.
E0 (yolov8n.pt) keeps only COCO classes car/bus/truck (2, 5, 7).

Predictions use the settings of the notebook's coco_forgetting(): 640 px, conf CONF (0.001), NMS IoU 0.7, agnostic
NMS, up to 300 detections; detections more than 50% inside a car/bus/truck crowd box are dropped; ground truth =
non-crowd COCO categories 3, 6, 8; class-agnostic torchmetrics scoring through the notebook's new_metric().
The notebook's imports, settings, load_inputs, new_metric and greedy_match are executed through nbcode.py.
Gate: the metrics on all 5,000 images must reproduce results/finetune/forgetting_coco.csv within 1e-4.
Then: metrics on the 707 images with vehicles; on the 4,293 vehicle-free images, detections at score >= LABEL_CONF
(0.25) and the COCO category (any, crowd included) each one overlaps best (IoU >= 0.5, else "background");
precision and recall at score >= 0.25 on the 707 vehicle images with greedy_match (IoU >= 0.5, each GT once);
a figure of the 6 vehicle-free images with the most C0 detections.

Run from the project folder: python extra_analyses/run_coco_c0_diagnosis.py   (about 2 minutes on the GPU, then a few
minutes of metric computation; needs COCO val2017 in data/coco/, from run_coco_forgetting.py)
Caches predictions in work/coco_check/preds_<label>.pkl (reused on a rerun).
Writes results/extra/coco_c0_diagnosis.csv, coco_c0_fp_categories.csv and coco_c0_fp_examples.png."""
import ast, io, json, os, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbcode import cells, _only, _no_side_effects

assert os.environ.get("FT_SMOKE") != "1", "unset FT_SMOKE: this check must run on the full COCO val2017 set"
T0 = time.time()
c = cells()
for k, marker in ((1, "from ultralytics import YOLO"), (2, "LABEL_CONF ="), (18, "def load_inputs"),
                  (20, "def new_metric"), (24, "def greedy_match"), (27, "def coco_forgetting")):
    assert marker in c[k], f"code cell {k + 1} no longer defines {marker!r}"
for s in ("imgsz=640, conf=CONF, iou=0.7", "max_det=300, classes=classes, agnostic_nms=True", "<= 0.5", "VEH = {3, 6, 8}"):
    assert s in c[27], f"coco_forgetting() changed: {s!r} not found"

G = {"display": print}
exec(c[1], G)                                   # cell 2: imports (+ environment print, CUDA assert)
exec(_no_side_effects(c[2]), G)                 # cell 3: settings, without mkdir and print
assert G["SMOKE"] is False
exec(_only(c[18], (ast.FunctionDef,)), G)       # cell 19: load_inputs
exec(c[20], G)                                  # cell 21: new_metric, BATCH_EVAL, box_iou
exec(_only(c[24], (ast.FunctionDef,)), G)       # cell 25: greedy_match (functions only)
np, pd, torch, YOLO, plt, cv2 = G["np"], G["pd"], G["torch"], G["YOLO"], G["plt"], G["cv2"]
CONF, LABEL_CONF, DEVICE = G["CONF"], G["LABEL_CONF"], G["DEVICE"]

PROJ = Path.cwd()
COCO = PROJ / "data" / "coco"
CACHE = PROJ / "work" / "coco_check"
EXTRA = PROJ / "results" / "extra"
CACHE.mkdir(parents=True, exist_ok=True)
MODELS = [("E0_yolov8n_zeroshot_640", "yolov8n.pt", [2, 5, 7]),
          ("C0_default_640", str(PROJ / "runs" / "finetune" / "C0_default_640" / "weights" / "best.pt"), None)]

# ---- COCO annotations, as in coco_forgetting()
ann = json.loads((COCO / "annotations" / "instances_val2017.json").read_text())
CAT = {k["id"]: k["name"] for k in ann["categories"]}
VEH = {3, 6, 8}
gt, crowd, anyobj = {}, {}, {}
for a in ann["annotations"]:
    x, y, w, h = a["bbox"]; box = [x, y, x + w, y + h]
    anyobj.setdefault(a["image_id"], []).append((box, CAT[a["category_id"]]))          # every annotation, any class
    if a["category_id"] in VEH:
        (crowd if a.get("iscrowd") else gt).setdefault(a["image_id"], []).append(box)
images = sorted(ann["images"], key=lambda im: im["id"])
IDX_ALL = list(range(len(images)))
IDX_VEH = [i for i, im in enumerate(images) if im["id"] in gt]
IDX_FREE = [i for i, im in enumerate(images) if im["id"] not in gt]
print(f"images: {len(IDX_ALL):,} total | {len(IDX_VEH):,} with car/bus/truck | {len(IDX_FREE):,} without")
assert (len(IDX_ALL), len(IDX_VEH), len(IDX_FREE)) == (5000, 707, 4293)
gt_t = [torch.tensor(gt.get(im["id"], []), dtype=torch.float32).reshape(-1, 4) for im in images]


# ---- 1. predictions (once per model, cached)
def predict(label, weights, classes):
    f = CACHE / f"preds_{label}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    model, preds = YOLO(weights), []
    for i in G["tqdm"](range(0, len(images), G["BATCH_EVAL"]), desc=f"COCO | {label}", mininterval=10):
        chunk = images[i:i + G["BATCH_EVAL"]]
        rs = model.predict(G["load_inputs"]([COCO / "val2017" / im["file_name"] for im in chunk], None), imgsz=640,
                           conf=CONF, iou=0.7, max_det=300, classes=classes, agnostic_nms=True, device=DEVICE, verbose=False)
        for im, r in zip(chunk, rs):
            pb, ps, pc = r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.cpu()
            cr = torch.tensor(crowd.get(im["id"], []), dtype=torch.float32).reshape(-1, 4)
            if len(cr) and len(pb):                   # same crowd filter as coco_forgetting()
                inter = (torch.min(pb[:, None, 2:], cr[None, :, 2:]) - torch.max(pb[:, None, :2], cr[None, :, :2])).clamp(min=0).prod(2)
                k = (inter / ((pb[:, 2:] - pb[:, :2]).prod(1, keepdim=True) + 1e-9)).max(1).values <= 0.5
                pb, ps, pc = pb[k], ps[k], pc[k]
            preds.append((pb, ps, pc.long()))
    out = {"names": dict(model.names), "preds": preds}
    f.write_bytes(pickle.dumps(out))
    return out


def metrics(preds, idx):
    m = G["new_metric"]()
    for i in idx:
        pb, ps, _ = preds[i]
        m.update([{"boxes": pb, "scores": ps, "labels": torch.zeros(len(pb), dtype=torch.long)}],
                 [{"boxes": gt_t[i], "labels": torch.zeros(len(gt_t[i]), dtype=torch.long)}])
    r = m.compute()
    return {"mAP50": float(r["map_50"]), "mAP50-95": float(r["map"]), "AP_small": float(r["map_small"])}


P = {label: predict(label, w, cls) for label, w, cls in MODELS}
t_gpu = time.time() - T0
rows, fp_rows = [], []
ref = pd.read_csv(PROJ / "results" / "finetune" / "forgetting_coco.csv").set_index("label")

# ---- 2. gate + 3. vehicle images only
print("\nGATE: all 5,000 images vs results/finetune/forgetting_coco.csv")
for label, _, _ in MODELS:
    for name, idx in (("all 5000", IDX_ALL), ("707 with vehicles", IDX_VEH)):
        r = metrics(P[label]["preds"], idx)
        if name == "all 5000":
            d = {k: abs(r[k] - ref.loc[label, k]) for k in r}
            print(f"  {label}: reproduced {r['mAP50']:.3f} / {r['mAP50-95']:.3f} / {r['AP_small']:.3f} | csv "
                  f"{ref.loc[label, 'mAP50']:.3f} / {ref.loc[label, 'mAP50-95']:.3f} / {ref.loc[label, 'AP_small']:.3f} "
                  f"| max |diff| {max(d.values()):.1e}")
            assert max(d.values()) < 1e-4, f"gate failed for {label}: {d}"
        rows += [{"model": label, "image_set": name, "images": len(idx), "measure": k, "value": v} for k, v in r.items()]

# ---- 4. detections on vehicle-free images at score >= LABEL_CONF, and what they overlap
for label, _, _ in MODELS:
    names, preds = P[label]["names"], P[label]["preds"]
    n_det, n_img, cats, cls_count = 0, 0, {}, {}
    for i in IDX_FREE:
        pb, ps, pc = preds[i]
        keep = ps >= LABEL_CONF
        pb, pc = pb[keep], pc[keep]
        n_det += len(pb); n_img += int(len(pb) > 0)
        for cid in pc.tolist():
            cls_count[names[cid]] = cls_count.get(names[cid], 0) + 1
        objs = anyobj.get(images[i]["id"], [])
        if len(pb):
            if objs:
                iou = G["box_iou"](pb, torch.tensor([b for b, _ in objs], dtype=torch.float32)).numpy()
                best, arg = iou.max(1), iou.argmax(1)
            else:
                best, arg = np.zeros(len(pb)), np.zeros(len(pb), int)
            for b, a in zip(best, arg):
                key = objs[a][1] if b >= 0.5 else "background (IoU < 0.5)"
                cats[key] = cats.get(key, 0) + 1
    S = f"{len(IDX_FREE)} vehicle-free"
    rows += [{"model": label, "image_set": S, "images": len(IDX_FREE), "measure": k, "value": v} for k, v in
             (("detections at score >= 0.25", n_det), ("detections per image", n_det / len(IDX_FREE)),
              ("images with >= 1 detection", n_img))]
    rows += [{"model": label, "image_set": S, "images": len(IDX_FREE), "measure": f"detections predicted as {k}", "value": v}
             for k, v in sorted(cls_count.items(), key=lambda kv: -kv[1])]
    fp_rows += [{"model": label, "category": k, "n": v, "share": v / max(n_det, 1)}
                for k, v in sorted(cats.items(), key=lambda kv: -kv[1])]

# ---- 5. precision / recall at score >= 0.25 on the 707 vehicle images (greedy_match, IoU >= 0.5)
for label, _, _ in MODELS:
    tp = fp = fn = 0
    for i in IDX_VEH:
        pb, ps, _ = P[label]["preds"][i]
        o = torch.argsort(ps, descending=True, stable=True); pb, ps = pb[o], ps[o]
        pb = pb[ps >= LABEL_CONF]
        m = G["greedy_match"](pb, gt_t[i])
        t = int((m >= 0).sum()); tp += t; fp += len(pb) - t; fn += len(gt_t[i]) - t
    rows += [{"model": label, "image_set": "707 with vehicles", "images": len(IDX_VEH), "measure": k, "value": v} for k, v in
             (("TP at score >= 0.25", tp), ("FP at score >= 0.25", fp), ("FN at score >= 0.25", fn),
              ("precision at score >= 0.25", tp / max(tp + fp, 1)), ("recall at score >= 0.25", tp / max(tp + fn, 1)))]

diag = pd.DataFrame(rows); fpc = pd.DataFrame(fp_rows)
diag.to_csv(EXTRA / "coco_c0_diagnosis.csv", index=False)
fpc.to_csv(EXTRA / "coco_c0_fp_categories.csv", index=False)

# ---- 6. figure: 6 vehicle-free images with the most C0 detections at score >= 0.25
C0 = P["C0_default_640"]
n25 = {i: int((C0["preds"][i][1] >= LABEL_CONF).sum()) for i in IDX_FREE}
top = sorted(IDX_FREE, key=lambda i: (-n25[i], images[i]["id"]))[:6]
fig, axes = plt.subplots(3, 2, figsize=(12, 13))
for ax, i in zip(axes.flat, top):
    im = images[i]
    ax.imshow(cv2.cvtColor(cv2.imread(str(COCO / "val2017" / im["file_name"])), cv2.COLOR_BGR2RGB))
    for (x1, y1, x2, y2), nm in anyobj.get(im["id"], []):
        if nm == "person":
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=0.8))
    pb, ps, pc = C0["preds"][i]
    for b, s, k in zip(pb.tolist(), ps.tolist(), pc.tolist()):
        if s >= LABEL_CONF:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=1.5))
            ax.text(b[0], b[1] - 2, f"{C0['names'][k]} {s:.2f}", color="white", fontsize=7,
                    bbox=dict(fc="red", ec="none", pad=1))
    ax.set_title(f"COCO {im['file_name']}: {n25[i]} C0 detections, no car/bus/truck", fontsize=9); ax.axis("off")
fig.suptitle("C0 (fine-tuned on UA-DETRAC) at score >= 0.25 on vehicle-free COCO val2017 images\n"
             "red: C0 detection (class score); green: COCO person boxes", fontsize=11)
plt.tight_layout(rect=(0, 0, 1, 0.96))
for dpi in (100, 90, 80, 70, 60, 50):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi)
    if buf.tell() < 1_000_000:
        break
(EXTRA / "coco_c0_fp_examples.png").write_bytes(buf.getvalue()); plt.close(fig)
print(f"\nfigure: dpi {dpi}, {buf.tell():,} bytes, images {[images[i]['file_name'] for i in top]}")

# ---- 8. printout
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(f"\n{EXTRA / 'coco_c0_diagnosis.csv'}:\n" + diag.round(3).to_string(index=False))
print(f"\n{EXTRA / 'coco_c0_fp_categories.csv'} (top 10 per model):")
for label, d in fpc.groupby("model", sort=False):
    print(d.head(10).round(3).to_string(index=False))
    p = d[d.category == "person"]
    print(f"  {label}: share on person = {float(p.share.iloc[0]) if len(p) else 0.0:.3f}\n")
print(f"GPU/prediction part {t_gpu / 60:.1f} min | total {(time.time() - T0) / 60:.1f} min")
