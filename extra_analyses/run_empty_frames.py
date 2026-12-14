"""Training/validation frames left with no box after the ignored-region filter (report section 3.3).

Run from the project folder: python extra_analyses/run_empty_frames.py   (seconds; needs work/detrac_train_yolo from
the conversion step of finetune_yolo_uadetrac.ipynb). Writes results/extra/empty_frames.csv.
"""
from pathlib import Path
import pandas as pd

LABELS = Path("work/detrac_train_yolo/labels")
rows = []
for subset in ("train", "val"):
    files = sorted((LABELS / subset).glob("*.txt"))
    empty = [f for f in files if not f.read_text().strip()]
    rows.append({"subset": subset, "frames": len(files), "empty_label_files": len(empty),
                 "pct_empty": round(100 * len(empty) / len(files), 3), "examples": " ".join(f.stem for f in empty[:5])})
df = pd.DataFrame(rows)
Path("results/extra").mkdir(parents=True, exist_ok=True)
df.to_csv("results/extra/empty_frames.csv", index=False)
print(df.to_string(index=False))
