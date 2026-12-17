"""Assemble the CSVs for the sensitivity without MVI_40892, H1 across seeds and zero-shot 960 px vs C0 from boot_raw.json (new bootstraps) and the existing comparison CSVs (read-only).

Run from the project folder: python extra_analyses/collect.py   (seconds; run after run_boot.py)
Writes results/extra/sensitivity_drop_MVI_40892.csv, h1_seeds.csv, e0_960_vs_c0.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

EXTRA = Path("results/extra")
raw = pd.DataFrame(json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else EXTRA / "boot_raw.json").read_text()))
cmp = pd.read_csv("results/finetune/comparisons.csv")
cmpw = pd.read_csv("results/finetune/comparisons_by_weather.csv")
COLS = ["diff", "diff_ci_lo", "diff_ci_hi", "significant"]
METRICS = ["mAP50", "mAP50-95", "AP_small"]


def orig(a, b, metric, cond):
    if cond == "all":
        r = cmp[(cmp.A == a) & (cmp.B == b) & (cmp.metric == metric)]
    else:
        r = cmpw[(cmpw.A == a) & (cmpw.B == b) & (cmpw.metric == metric) & (cmpw.condition == cond)]
    if len(r):
        return r.iloc[0][COLS].to_dict(), "existing results/finetune CSV"
    r = raw[(raw.item == "#5") & (raw.A == a) & (raw.B == b) & (raw.metric == metric) & (raw.condition == cond) & (raw.videos == "40")]
    return r.iloc[0][COLS].to_dict(), "recomputed (40 videos)"


# ---- sensitivity without MVI_40892
rows = []
for _, d in raw[(raw.item == "#5") & (raw.videos != "40")].iterrows():
    o, src = orig(d.A, d.B, d.metric, d.condition)
    rows.append({"comparison": d.comparison, "A": d.A, "B": d.B, "condition": d.condition, "metric": d.metric,
                 "diff_40": o["diff"], "ci_lo_40": o["diff_ci_lo"], "ci_hi_40": o["diff_ci_hi"], "significant_40": bool(o["significant"]),
                 "diff_39": d["diff"], "ci_lo_39": d.diff_ci_lo, "ci_hi_39": d.diff_ci_hi, "significant_39": bool(d.significant),
                 "conclusion_changed": bool(o["significant"]) != bool(d.significant), "source_40": src})
d5 = pd.DataFrame(rows).sort_values(["comparison", "metric"])
d5.to_csv(EXTRA / "sensitivity_drop_MVI_40892.csv", index=False)

# ---- H1 across seeds
s0 = cmp[(cmp.A == "E0_yolov8n_zeroshot_640") & (cmp.B == "C0_default_640")].assign(seed=0)
s12 = raw[raw.item == "#6"].assign(seed=lambda x: x.B.map({"C0_default_640_s1": 1, "C0_default_640_s2": 2}))
keep = ["seed", "A", "B", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant"]
d6 = pd.concat([s0[keep], s12[keep]]).sort_values(["metric", "seed"])
summ = d6.groupby("metric")["diff"].agg(["mean", "std"]).reset_index()
d6 = pd.concat([d6, pd.DataFrame([{"seed": "mean ± SD (3 seeds)", "metric": r.metric, "diff": r["mean"], "diff_sd": r["std"]}
                                  for _, r in summ.iterrows()])])
d6.to_csv(EXTRA / "h1_seeds.csv", index=False)

# ---- zero-shot 960 px vs C0
d7 = raw[raw.item == "#7"][["condition", "A", "B", "metric", "A_point", "B_point", "diff", "diff_ci_lo", "diff_ci_hi", "significant", "n_videos"]]
d7 = d7.assign(order=d7.condition.map({"all": 0, "sunny": 1, "cloudy": 2, "rainy": 3, "night": 4})).sort_values(["order", "metric"]).drop(columns="order")
d7.to_csv(EXTRA / "e0_960_vs_c0.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name, d in (("#5", d5), ("#6", d6), ("#7", d7)):
    print(f"===== {name}"); print(d.round(3).to_string(index=False))
