"""Scored small-box counts (box protocol and 3-class protocol) and the MVI_40892 profile.

Run from the project folder: python extra_analyses/run_counts.py   (a few minutes; CPU)
Writes results/extra/small_box_counts.csv and MVI_40892_profile.csv."""
import sys, pickle, collections
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nbcode import load_full

EXTRA = Path("results/extra"); EXTRA.mkdir(exist_ok=True)
G = load_full()
SMALL = G["SMALL_MAX"]; samples = G["test_samples"]; WEATHER = G["WEATHER"]

# ---- scored small-box counts: count from the label files, applying each protocol's own filters
rows = []
acc = {p: collections.defaultdict(lambda: [set(), 0, 0, 0]) for p in ("box", "3class")}
for img_p, lbl_p, cond in samples:
    seq = G["seq_of"](lbl_p)
    H, W = (s - 1 for s in G["TEST_II"][seq].shape)                    # frame size from the ignored-region integral image
    gt = G["load_gt"](lbl_p, W, H)                                     # boxes exactly as the box evaluator builds them
    _, gc = G["load_gt_cls"](lbl_p, W, H)                              # class ids, same line order
    assert len(gc) == len(gt)
    keep = G["ioa_ignored"](gt, seq) <= 0.5                            # ignored-region filter: keep IoA <= 0.5
    area = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).numpy()
    for p, m in (("box", keep), ("3class", keep & (gc != G["VAN"]).numpy())):
        a = acc[p][cond]; a[0].add(seq); a[1] += 1; a[2] += int(m.sum()); a[3] += int((m & (area <= SMALL)).sum())
names = {"box": "box protocol (class-agnostic, vans included): AP_small denominator used by every bootstrap",
         "3class": "3-class label protocol (van ground truth removed)"}
for p in ("box", "3class"):
    tot = [set(), 0, 0, 0]
    for c in WEATHER + ["all"]:
        v, f, g, s = (acc[p][c] if c != "all" else tot)
        if c != "all":
            tot[0] |= v; tot[1] += f; tot[2] += g; tot[3] += s
        rows.append(dict(protocol=names[p], condition=c, n_videos=len(v), n_frames=f, gt_boxes_scored=g,
                         gt_small_scored=s, pct_small=round(100 * s / g, 2)))
df3 = pd.DataFrame(rows)

# cross-check the box-protocol counts against the cached match records (n_gt, n_gt_s)
recs = pickle.loads(Path("results/finetune/records/E0_yolov8n_zeroshot_640__UA-DETRAC.pkl").read_bytes())[1]
chk = sum(r["n_gt"] for r in recs), sum(r["n_gt_s"] for r in recs)
box_all = df3[(df3.protocol == names["box"]) & (df3.condition == "all")].iloc[0]
assert (box_all.gt_boxes_scored, box_all.gt_small_scored) == chk, (box_all.to_dict(), chk)
df3.to_csv(EXTRA / "small_box_counts.csv", index=False)
print(df3.to_string(index=False))
print("cross-check with match records:", chk, "OK")

# ---- profile of MVI_40892 (for the sensitivity without MVI_40892)
from nbcode import load_boot
B = load_boot()
models = ["E0_yolov8n_zeroshot_640", "E0_yolo11n_zeroshot_640", "C0_default_640", "C2_cctv_640", "E0_yolov8n_zeroshot_960", "C3_default_960"]
prof = []
for lab in models:
    rr = pickle.loads(Path(f"results/finetune/records/{lab}__UA-DETRAC.pkl").read_bytes())[1]
    P = B["prep"](rr); wg = np.array([1.0 if g == "MVI_40892" else 0.0 for g in P["groups"]])
    one, allv = B["ap_from"](P, wg), B["ap_from"](P, np.ones(len(P["groups"])))
    prof.append(dict(model=lab, **{f"{k} MVI_40892": round(v, 3) for k, v in one.items()}, **{f"{k} all 40": round(v, 3) for k, v in allv.items()}))
v = [r for r in recs if r["group"] == "MVI_40892"]
small_by_video = collections.Counter(); cond_of = {}
for r in recs:
    small_by_video[r["group"]] += r["n_gt_s"]; cond_of[r["group"]] = r["cond"]
rainy_small = sum(n for g, n in small_by_video.items() if cond_of[g] == "rainy")
print(f"\nMVI_40892: weather {v[0]['cond']}, {len(v)} frames, {sum(r['n_gt'] for r in v)} scored GT, "
      f"{small_by_video['MVI_40892']} small GT = {100 * small_by_video['MVI_40892'] / chk[1]:.1f}% of all {chk[1]} small "
      f"and {100 * small_by_video['MVI_40892'] / rainy_small:.1f}% of {rainy_small} rainy small; "
      f"next largest: {small_by_video.most_common(3)[1:]}")
pd.DataFrame(prof).to_csv(EXTRA / "MVI_40892_profile.csv", index=False)
print(pd.DataFrame(prof).to_string(index=False))
