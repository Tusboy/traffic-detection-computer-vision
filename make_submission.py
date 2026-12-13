"""Build submission/code.zip: code, notebooks without outputs, configuration and result tables (limit 5 MB).

Run from the project folder:  python make_submission.py

Included: every .py in this folder and in extra_analyses/, every notebook in this folder with its outputs removed
(done in memory; the original notebooks are not changed), requirements.txt, README.md, extra_analyses/README.md,
runs/finetune/*/args.yaml, the train/validation split (work/detrac_train_yolo/split.json, stored as configs/split.json)
and every results/**/*.csv.
Not included: data/, work/, weights, *.pt, images, __pycache__/.
"""
import sys
import zipfile
from pathlib import Path

import nbformat

PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "submission" / "code.zip"
LIMIT = 5 * 1024 * 1024
SPLIT = PROJECT / "work" / "detrac_train_yolo" / "split.json"     # inside work/, so added explicitly
EXCLUDED_DIRS = {"data", "work", "weights", "__pycache__", "submission", ".git", ".claude"}
EXCLUDED_SUFFIXES = {".pt", ".png", ".jpg", ".jpeg", ".mp4", ".zip"}


def stripped(nb_path):
    nb = nbformat.read(str(nb_path), as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    nb.metadata.pop("widgets", None)
    return nbformat.writes(nb)


def files():
    picked = [p for p in PROJECT.glob("*.py")]
    picked += sorted((PROJECT / "extra_analyses").glob("*.py"))
    picked += [PROJECT / n for n in ("requirements.txt", "README.md", "extra_analyses/README.md")]
    picked += sorted((PROJECT / "runs" / "finetune").glob("*/args.yaml"))
    picked += sorted((PROJECT / "results").rglob("*.csv"))
    picked += sorted(PROJECT.glob("*.ipynb"))
    keep = []
    for p in picked:
        rel = p.relative_to(PROJECT)
        if not p.is_file():
            sys.exit(f"missing required file: {rel}")
        if set(rel.parts[:-1]) & EXCLUDED_DIRS or p.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        keep.append(p)
    return sorted(set(keep))


def main():
    OUT.parent.mkdir(exist_ok=True)
    chosen = files()
    if not SPLIT.is_file():
        sys.exit(f"missing {SPLIT.relative_to(PROJECT)}: run the split step of finetune_yolo_uadetrac.ipynb first")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in chosen:
            arc = p.relative_to(PROJECT).as_posix()
            if p.suffix == ".ipynb":
                z.writestr(arc, stripped(p))
            else:
                z.write(p, arc)
        z.write(SPLIT, "configs/split.json")
    size = OUT.stat().st_size
    kinds = {}
    for p in chosen:
        kinds[p.suffix] = kinds.get(p.suffix, 0) + 1
    kinds[".json"] = 1                                                # configs/split.json
    print(f"{OUT.relative_to(PROJECT)}: {len(chosen) + 1} files, {size / 1024 / 1024:.2f} MB  {dict(sorted(kinds.items()))}")
    if size > LIMIT:
        sys.exit(f"ERROR: {size / 1024 / 1024:.2f} MB is over the 5 MB limit")


if __name__ == "__main__":
    main()
