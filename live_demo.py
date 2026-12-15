"""Live demo: zero-shot YOLOv8n (COCO) vs fine-tuned YOLOv8n (BEST = C2) side by side on unseen traffic video.

Both models see the same frame at the same settings, so any difference on screen comes from fine-tuning
alone: 640 px, confidence 0.25 and class-agnostic NMS, the settings of the notebook's label evaluation and
failure gallery (the mAP evaluation uses confidence 0.001 to draw the full precision-recall curve). Default source: UA-DETRAC test videos, which were never used for training,
validation or model selection.

Examples (run from the project folder):
    python live_demo.py                                  # MVI_39311 (sunny), then MVI_40761 (night)
    python live_demo.py --video MVI_40761 --ignored      # shade the regions UA-DETRAC does not score
    python live_demo.py --video my_clip.mp4              # any traffic video file
    python live_demo.py --video 0                        # webcam
    python live_demo.py --save demo.mp4 --no-window      # record a backup video without opening a window
    python live_demo.py --video data/ood/clip.mp4 --save results/demo/ood_demo.mp4 --no-window \
        --stats-prefix ood --snap-frames 96 192         # clip from outside UA-DETRAC (see results/demo/ood_source.txt)

At the end it writes <stats-dir>/<prefix>_timing.csv (mean and median ms per frame per model, per video and overall)
and <stats-dir>/<prefix>_figure_counts.csv (vehicles found by each model at the frames used for the report figure);
<prefix> is "demo" unless --stats-prefix is given. With --snap-frames it also saves the side-by-side image at those
frames as <prefix>_frame_<i>.png and their per-class vehicle counts as <prefix>_frame_counts.csv.
Frames wider than 960 px (e.g. 1080p clips) are drawn at 960 px per panel; the models still see the full frame.

Keys in the window: space = pause / resume, n = next video, q or Esc = quit.
"""
import argparse
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT / "data" / "ua-detrac"
ZERO_SHOT = PROJECT / "yolov8n.pt"
FINE_TUNED = PROJECT / "runs" / "finetune" / "C2_cctv_640" / "weights" / "best.pt"   # BEST, chosen on validation
VEHICLE_COCO_IDS = [2, 3, 5, 7]          # COCO car, motorcycle, bus, truck: the zero-shot vehicle classes
COLOURS = {"car": (60, 180, 75), "bus": (0, 130, 255), "van": (230, 50, 230), "others": (0, 215, 255),
           "truck": (0, 215, 255), "motorcycle": (255, 200, 0)}                 # BGR
HEADER = 64                                                                     # pixels of text above each panel
FIGURE_FRAMES = [("MVI_39311", 61), ("MVI_40761", 221)]                       # frames of the report figure (C.40)
REPORT_FRAMES = 300                                                             # the report's timing used 300 frames per video
PANEL_MAX_W = 960                                                               # drawn width per panel (UA-DETRAC is 960 px)
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def is_file_or_cam(source):
    return source.isdigit() or Path(source).suffix.lower() in VIDEO_EXT


def image_root():
    """Folder that holds one sub-folder of JPG frames per UA-DETRAC video (searched: copies nest it differently)."""
    first = next((p for p in (DATA_ROOT / "DETRAC-Images").rglob("MVI_*") if p.is_dir()), None)
    return first.parent if first else None


def ignored_boxes(name):
    """UA-DETRAC 'ignored regions' of a video (left, top, width, height): areas the official evaluation skips."""
    xml = next(DATA_ROOT.rglob(f"{name}.xml"), None)
    if xml is None:
        return []
    ign = ET.parse(xml).getroot().find("ignored_region")
    return [] if ign is None else [[float(b.get(k)) for k in ("left", "top", "width", "height")] for b in ign.findall("box")]


def frames(source, img_root):
    """Yield BGR frames from a UA-DETRAC video name (folder of JPGs), a video file, or a webcam index."""
    if is_file_or_cam(source):
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {source}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()
    else:
        folder = img_root / source if img_root else Path(source)
        jpgs = sorted(folder.glob("*.jpg"))
        if not jpgs:
            raise SystemExit(f"no frames found for {source} (looked in {folder})")
        for p in jpgs:
            frame = cv2.imread(str(p))
            if frame is not None:
                yield frame


def draw_panel(frame, result, title, ms, shade):
    """Boxes + a header with the model name, vehicles per class and the model's own inference time."""
    scale = min(1.0, PANEL_MAX_W / frame.shape[1])                  # draw large frames smaller; boxes scaled to match
    img = frame.copy() if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if shade:
        overlay = img.copy()
        for l, t, w, h in shade:
            l, t, w, h = (v * scale for v in (l, t, w, h))
            cv2.rectangle(overlay, (int(l), int(t)), (int(l + w), int(t + h)), (90, 90, 90), -1)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    names = result.names
    counts = Counter()
    for (x1, y1, x2, y2), c, s in zip((result.boxes.xyxy.cpu().numpy() * scale).astype(int),
                                      result.boxes.cls.cpu().numpy().astype(int), result.boxes.conf.cpu().numpy()):
        name = names[c]
        counts[name] += 1
        col = COLOURS.get(name, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{name} {s:.2f}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    head = np.zeros((HEADER, img.shape[1], 3), np.uint8)
    cv2.putText(head, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    summary = f"{sum(counts.values())} vehicles: " + ", ".join(f"{k} {v}" for k, v in counts.most_common())
    cv2.putText(head, summary[:90], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    timing = f"{ms:5.1f} ms  ({1000 / max(ms, 1e-3):4.0f} FPS)"
    cv2.putText(head, timing, (img.shape[1] - 230, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 1, cv2.LINE_AA)
    return np.vstack([head, img]), counts


class TkViewer:
    """Window for OpenCV builds without GUI support (opencv-python-headless): Tkinter + Pillow."""

    def __init__(self, title, max_width):
        import tkinter as tk
        from PIL import Image, ImageTk
        self.Image, self.ImageTk = Image, ImageTk
        self.root = tk.Tk()
        self.root.title(title)
        self.label = tk.Label(self.root, bg="black")
        self.label.pack()
        self.key, self.closed = None, False
        self.max_width = min(max_width, self.root.winfo_screenwidth() - 40)
        self.root.bind("<Key>", lambda e: setattr(self, "key", e.keysym))
        self.root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "closed", True))

    def show(self, bgr):
        h, w = bgr.shape[:2]
        if w > self.max_width:
            bgr = cv2.resize(bgr, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        photo = self.ImageTk.PhotoImage(self.Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.label.configure(image=photo)
        self.label.image = photo                       # keep a reference, or Tk shows nothing
        self.root.update()

    def poll(self):
        if self.closed:
            return "q"
        self.root.update()
        k, self.key = self.key, None
        return {"space": " ", "Escape": "q"}.get(k, k)

    def close(self):
        if not self.closed:
            self.root.destroy()


class CvViewer:
    """Plain cv2.imshow window, used when the installed OpenCV has GUI support."""

    def __init__(self, title, max_width):
        self.title, self.max_width = title, max_width
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    def show(self, bgr):
        cv2.imshow(self.title, bgr)

    def poll(self):
        k = cv2.waitKey(1) & 0xFF
        return {32: " ", 27: "q"}.get(k, chr(k) if k != 255 else None)

    def close(self):
        cv2.destroyAllWindows()


def make_viewer(title, max_width):
    has_gui = "GUI:                           NONE" not in cv2.getBuildInformation()
    return CvViewer(title, max_width) if has_gui else TkViewer(title, max_width)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", nargs="+", default=["MVI_39311", "MVI_40761"],
                    help="UA-DETRAC video name(s), video file(s) or a webcam index")
    ap.add_argument("--zero-shot", default=str(ZERO_SHOT), help="COCO weights for the left panel")
    ap.add_argument("--fine-tuned", default=str(FINE_TUNED), help="fine-tuned weights for the right panel")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ignored", action="store_true", help="shade UA-DETRAC ignored regions (not scored)")
    ap.add_argument("--save", help="also write the side-by-side stream to this .mp4 (backup for the demo)")
    ap.add_argument("--no-window", action="store_true", help="do not open a window (use with --save)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop each video after this many frames (0 = all)")
    ap.add_argument("--fps", type=float, default=25, help="playback speed cap; 0 = as fast as possible")
    ap.add_argument("--width", type=int, default=1800, help="maximum window width in pixels")
    ap.add_argument("--stats-dir", default=str(PROJECT / "results" / "demo"), help="where the timing and count CSVs go")
    ap.add_argument("--stats-prefix", default="demo", help="file name prefix of the CSVs and snapshots")
    ap.add_argument("--snap-frames", type=int, nargs="+", default=[],
                    help="frame numbers (1-based, as shown on screen) to save as <prefix>_frame_<i>.png")
    args = ap.parse_args()

    if not Path(args.fine_tuned).exists():
        raise SystemExit(f"fine-tuned weights not found: {args.fine_tuned}")
    zs, ft = YOLO(args.zero_shot), YOLO(args.fine_tuned)
    img_root = image_root()
    viewer = None if args.no_window else make_viewer("Zero-shot vs fine-tuned YOLOv8n", args.width)
    writer, totals, quit_all, log = None, {"zs": [], "ft": []}, False, []
    print(f"device {args.device} | left {Path(args.zero_shot).name} (COCO) | right {Path(args.fine_tuned)}")

    snaps = []                                                         # (video, frame, model, counts) at --snap-frames
    for source in args.video:
        shade = ignored_boxes(source) if args.ignored and not source.isdigit() else []
        label = Path(source).name if is_file_or_cam(source) and not source.isdigit() else source
        fps_out = 25
        if is_file_or_cam(source) and not source.isdigit():           # keep the clip's own frame rate in the MP4
            cap = cv2.VideoCapture(source)
            fps_out = cap.get(cv2.CAP_PROP_FPS) or 25
            cap.release()
        paused, n, ema = False, 0, {}                                  # ema: smoothed ms shown on screen
        stream = frames(source, img_root)
        frame = next(stream, None)
        if frame is None:
            continue
        for m, cls in ((zs, VEHICLE_COCO_IDS), (ft, None)):          # warm-up: CUDA init is not counted
            m.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=cls, agnostic_nms=True, device=args.device, verbose=False)
        while frame is not None:
            t_frame = time.perf_counter()
            if not paused:
                t0 = time.perf_counter()
                r_zs = zs.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=VEHICLE_COCO_IDS,
                                  agnostic_nms=True, device=args.device, verbose=False)[0]   # one box per vehicle
                t1 = time.perf_counter()
                r_ft = ft.predict(frame, imgsz=args.imgsz, conf=args.conf, agnostic_nms=True, device=args.device,
                                  verbose=False)[0]
                t2 = time.perf_counter()
                ms_zs, ms_ft = 1000 * (t1 - t0), 1000 * (t2 - t1)
                ema = {k: v if k not in ema else 0.9 * ema[k] + 0.1 * v for k, v in (('zs', ms_zs), ('ft', ms_ft))}
                left, c_zs = draw_panel(frame, r_zs, "Zero-shot YOLOv8n (COCO weights)", ema["zs"], shade)
                right, c_ft = draw_panel(frame, r_ft, "Fine-tuned YOLOv8n (C2, UA-DETRAC)", ema["ft"], shade)
                both = np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])
                cv2.putText(both, f"{label}  frame {n + 1}", (10, both.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                totals["zs"].append((ms_zs, sum(c_zs.values())))
                totals["ft"].append((ms_ft, sum(c_ft.values())))
                for model, ms, cnt in (("zero-shot", ms_zs, c_zs), ("fine-tuned", ms_ft, c_ft)):
                    log.append({"video": label, "frame": n + 1, "model": model, "ms": ms, "vehicles": sum(cnt.values()),
                                "per_class": ", ".join(f"{k} {v}" for k, v in cnt.most_common())})
                if n + 1 in args.snap_frames:
                    out = Path(args.stats_dir); out.mkdir(parents=True, exist_ok=True)
                    idx = args.snap_frames.index(n + 1) + 1
                    png = out / f"{args.stats_prefix}_frame_{idx}.png"
                    cv2.imwrite(str(png), both)
                    for model, cnt in (("zero-shot", c_zs), ("fine-tuned", c_ft)):
                        snaps.append({"image": png.name, "video": label, "frame": n + 1, "model": model,
                                      "vehicles": sum(cnt.values()), **{f"n_{k}": v for k, v in sorted(cnt.items())}})
                if args.save:
                    if writer is None:
                        size = (both.shape[1], both.shape[0])         # fixed by the first frame
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, size)
                    writer.write(both if (both.shape[1], both.shape[0]) == size else cv2.resize(both, size))
                n += 1
            if viewer:
                if not paused:
                    viewer.show(both)
                key = viewer.poll()
                if key == "q":
                    quit_all = True
                    break
                if key == "n":
                    break
                if key == " ":
                    paused = not paused
            if not paused:
                if args.max_frames and n >= args.max_frames:
                    break
                frame = next(stream, None)
                if args.fps > 0:                                       # play at about real-time speed
                    time.sleep(max(0.0, 1 / args.fps - (time.perf_counter() - t_frame)))
            else:
                time.sleep(0.03)
        if quit_all:
            break

    if writer:
        writer.release()
        print("saved", args.save)
    if viewer:
        viewer.close()
    for k, name in (("zs", "zero-shot"), ("ft", "fine-tuned")):
        if totals[k]:
            ms, cnt = np.array(totals[k]).T
            print(f"{name:10}: {len(ms)} frames | {ms.mean():.1f} ms/frame ({1000 / ms.mean():.0f} FPS) "
                  f"| {cnt.mean():.1f} vehicles per frame")
    if log:
        write_stats(log, args, snaps)


def write_stats(log, args, snaps=()):
    """<prefix>_timing.csv, <prefix>_figure_counts.csv and (with --snap-frames) <prefix>_frame_counts.csv."""
    import pandas as pd
    d = pd.DataFrame(log); out = Path(args.stats_dir); out.mkdir(parents=True, exist_ok=True)
    p = args.stats_prefix
    scopes = [(v, d[d.video == v]) for v in d.video.unique()] + [("all videos", d)]
    if d.frame.max() > REPORT_FRAMES:                                  # only meaningful for videos longer than that
        scopes.append((f"first {REPORT_FRAMES} frames of each video (report setting)", d[d.frame <= REPORT_FRAMES]))
    rows = []
    for scope, s in scopes:
        for model, g in s.groupby("model", sort=False):
            rows.append({"scope": scope, "model": model, "frames": len(g), "mean_ms": round(g.ms.mean(), 2),
                         "median_ms": round(g.ms.median(), 2), "fps_from_mean": round(1000 / g.ms.mean(), 1),
                         "vehicles_per_frame": round(g.vehicles.mean(), 2), "device": args.device, "imgsz": args.imgsz,
                         "conf": args.conf, "nms": "class-agnostic"})
    pd.DataFrame(rows).to_csv(out / f"{p}_timing.csv", index=False)
    print("wrote", out / f"{p}_timing.csv")
    figs = d[[(v, f) in FIGURE_FRAMES for v, f in zip(d.video, d.frame)]][["video", "frame", "model", "vehicles", "per_class"]]
    if len(figs):
        figs.to_csv(out / f"{p}_figure_counts.csv", index=False)
        print("wrote", out / f"{p}_figure_counts.csv")
    if snaps:
        s = pd.DataFrame(snaps)
        cls = sorted(c for c in s.columns if c.startswith("n_"))
        s[cls] = s[cls].fillna(0).astype(int)
        s[["image", "video", "frame", "model", "vehicles"] + cls].to_csv(out / f"{p}_frame_counts.csv", index=False)
        print("wrote", out / f"{p}_frame_counts.csv", "and", ", ".join(s.image.unique()))


if __name__ == "__main__":
    main()
