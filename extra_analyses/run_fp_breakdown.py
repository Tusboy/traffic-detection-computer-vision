"""False-positive types and recall by box size at confidence >= 0.25, for C2 (chosen model), zero-shot YOLOv8n and C0.

The saved match records (results/finetune/records/*.pkl) keep only scores and TP flags, not boxes, so the predictions
are recomputed with the notebook's own yolo_predictor (box protocol: 640 px, class-agnostic NMS, conf 0.001, max 300).
Gate: on the ignored-region-filtered boxes, the notebook's match_records() must reproduce every frame's saved record
(scores, TP flags, GT counts) exactly, so the boxes used here are the ones behind the reported results.

Then, per frame (functions from finetune_yolo_uadetrac.ipynb via nbcode): load_gt, ignored-region filter (IoA <= 0.5
kept, predictions and GT), predictions with score >= LABEL_CONF (0.25) ordered by score, greedy_match (IoU >= 0.5,
each GT once). An unmatched prediction is a duplicate if its best IoU with any GT is >= 0.5 (that GT was taken by a
higher-scoring prediction), a localisation error if 0.1 <= best IoU < 0.5, and background if best IoU < 0.1.
Sizes on the original 960x540 pixels: small <= 32^2, medium <= 96^2, large > 96^2 (predicted box for the FP table,
GT box for the recall table).

Run from the project folder: python extra_analyses/run_fp_breakdown.py   (about 15 minutes; needs the GPU)
    --plot-only redraws the figure from the CSV without inference.
Writes results/extra/fp_breakdown.csv, recall_by_size.csv and fp_breakdown.png."""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd

EXTRA = Path("results/extra")
MODELS = ["C2_cctv_640", "E0_yolov8n_zeroshot_640", "C0_default_640"]
CONDS = ["all", "sunny", "cloudy", "rainy", "night"]
SIZES = ["small", "medium", "large", "all"]
FP_TYPES = ["duplicate", "localisation", "background"]
MEDIUM_MAX = 96 ** 2


def size_of(area, small_max):
    return np.where(area <= small_max, "small", np.where(area <= MEDIUM_MAX, "medium", "large"))


def run():
    import torch
    from torchvision.ops import box_iou
    sys.path.insert(0, str(Path(__file__).parent))
    from nbcode import load_full
    G = load_full()
    samples, B, CONF25, SMALL = G["test_samples"], G["BATCH_EVAL"], G["LABEL_CONF"], G["SMALL_MAX"]
    assert CONF25 == 0.25
    weights = {"E0_yolov8n_zeroshot_640": ("yolov8n.pt", G["VEHICLE_COCO_IDS"]),
               "C2_cctv_640": ("runs/finetune/C2_cctv_640/weights/best.pt", None),
               "C0_default_640": ("runs/finetune/C0_default_640/weights/best.pt", None)}
    preds_rows, gt_rows, checks = [], [], {}
    for label in MODELS:
        w, cls = weights[label]
        saved = pickle.loads(Path(f"results/finetune/records/{label}__UA-DETRAC.pkl").read_bytes())[1]
        assert len(saved) == len(samples)
        run_ = G["yolo_predictor"](w, 640, cls)
        tp_lbl = 0                                                       # check (b): label-protocol GT
        for i in range(0, len(samples), B):
            chunk = samples[i:i + B]
            for j, ((img_p, lbl_p, cond), (pb, ps, (h, w_))) in enumerate(zip(chunk, run_([s[0] for s in chunk]))):
                seq = G["seq_of"](lbl_p)
                kp = torch.from_numpy(G["ioa_ignored"](pb, seq) <= 0.5)
                pb, ps = pb[kp], ps[kp]
                gt = G["load_gt"](lbl_p, w_, h)
                gt = gt[torch.from_numpy(G["ioa_ignored"](gt, seq) <= 0.5)]
                # gate: same boxes as the saved records
                rec, ref = G["match_records"](pb, ps, gt), saved[i + j]
                if not (ref["group"] == seq and ref["cond"] == cond and np.array_equal(rec["s"], ref["s"])
                        and np.array_equal(rec["tp"], ref["tp"]) and rec["n_gt"] == ref["n_gt"] and rec["n_gt_s"] == ref["n_gt_s"]):
                    raise SystemExit(f"STOP: {label} frame {img_p.name}: recomputed predictions differ from the saved record "
                                     f"(n {len(rec['s'])} vs {len(ref['s'])}, max |ds| "
                                     f"{np.abs(rec['s'] - ref['s']).max() if len(rec['s']) == len(ref['s']) and len(ref['s']) else 'n/a'})")
                # conf >= 0.25, ordered and matched exactly as evaluate_labels does
                k = ps >= CONF25
                o = torch.argsort(ps[k], descending=True)
                pb25 = pb[k][o]
                m = G["greedy_match"](pb25, gt)
                best = box_iou(pb25, gt).max(1).values.numpy() if len(pb25) and len(gt) else np.zeros(len(pb25))
                kind = np.where(m >= 0, "tp", np.where(best >= 0.5, "duplicate", np.where(best >= 0.1, "localisation", "background")))
                parea = ((pb25[:, 2] - pb25[:, 0]) * (pb25[:, 3] - pb25[:, 1])).numpy()
                for kd, sz in zip(kind, size_of(parea, SMALL)):
                    preds_rows.append((label, cond, sz, kd))
                garea = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).numpy()
                found = np.zeros(len(gt), bool); found[m[m >= 0]] = True
                for f, sz in zip(found, size_of(garea, SMALL)):
                    gt_rows.append((label, cond, sz, f))
                if label == "C2_cctv_640":                               # same matching on evaluate_labels' GT
                    gl, _ = G["load_gt_cls"](lbl_p, w_, h)
                    gl = gl[torch.from_numpy(G["ioa_ignored"](gl, seq) <= 0.5)]
                    tp_lbl += int((G["greedy_match"](pb25, gl) >= 0).sum())
        print(f"{label}: gate passed, all {len(samples)} frames reproduce the saved match records exactly")
        if label == "C2_cctv_640":
            checks["tp_label_gt"] = tp_lbl
        torch.cuda.empty_cache()
    P = pd.DataFrame(preds_rows, columns=["model", "condition", "size", "kind"])
    T = pd.DataFrame(gt_rows, columns=["model", "condition", "size", "found"])
    return P, T, checks


def tables(P, T):
    fp_rows, rc_rows = [], []
    for model in MODELS:
        for cond in CONDS:
            for size in SIZES:
                p = P[(P.model == model) & ((P.condition == cond) | (cond == "all")) & ((P["size"] == size) | (size == "all"))]
                t = T[(T.model == model) & ((T.condition == cond) | (cond == "all")) & ((T["size"] == size) | (size == "all"))]
                n, tp = len(p), int((p.kind == "tp").sum()); fp = n - tp
                c = {k: int((p.kind == k).sum()) for k in FP_TYPES}
                fp_rows.append(dict(model=model, condition=cond, size=size, n_pred=n, tp=tp, fp=fp,
                                    **{f"fp_{k}": v for k, v in c.items()},
                                    precision=round(tp / n, 4) if n else np.nan,
                                    **{f"pct_{k}": round(100 * v / fp, 1) if fp else np.nan for k, v in c.items()}))
                rc_rows.append(dict(model=model, condition=cond, size=size, n_gt=len(t), n_found=int(t.found.sum()),
                                    recall=round(t.found.mean(), 4) if len(t) else np.nan))
    return pd.DataFrame(fp_rows), pd.DataFrame(rc_rows)


def plot(fp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14})
    show = {"E0_yolov8n_zeroshot_640": "Zero-shot", "C2_cctv_640": "C2 (fine-tuned)"}
    colours = {"duplicate": "#4C78A8", "localisation": "#F58518", "background": "#54A24B"}
    d = fp[(fp["size"] == "all") & fp.model.isin(show)].set_index(["condition", "model"])
    fig, ax = plt.subplots(figsize=(1600 / 150, 5.2), dpi=150)
    width, x = 0.38, np.arange(len(CONDS))
    top = d.fp.max()
    for k, model in enumerate(show):
        xs = x + (k - 0.5) * width
        bottom = np.zeros(len(CONDS))
        for t in FP_TYPES:
            v = np.array([d.loc[(c, model), f"fp_{t}"] for c in CONDS], float)
            ax.bar(xs, v, width * 0.95, bottom=bottom, color=colours[t], label=t if k == 0 else None,
                   edgecolor="white", linewidth=0.6, hatch=None if k == 0 else "//")
            bottom += v
        for xi, b, c in zip(xs, bottom, CONDS):
            ax.text(xi, b + top * 0.015, f"P={d.loc[(c, model), 'precision']:.2f}", ha="center", va="bottom", fontsize=12)
        for xi in xs:
            ax.text(xi, -top * 0.035, "ZS" if k == 0 else "C2", ha="center", va="top", fontsize=12)
    ax.set_xticks(x, [c.capitalize() if c != "all" else "All" for c in CONDS])
    ax.tick_params(axis="x", pad=22, length=0)
    ax.set_ylabel("False positives (conf ≥ 0.25)")
    ax.set_ylim(0, top * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="FP type", ncol=3, loc="upper right", frameon=False, fontsize=12, title_fontsize=12)
    ax.set_title("False positives by type: zero-shot YOLOv8n (ZS, plain) vs fine-tuned C2 (hatched); P = precision", fontsize=14)
    fig.tight_layout()
    out = EXTRA / "fp_breakdown.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    kb = out.stat().st_size / 1024
    print(f"wrote {out} ({kb:.0f} KB)")
    assert kb <= 300, "figure larger than 300 KB"


def main():
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(EXTRA / "fp_breakdown.csv"))
        return
    P, T, checks = run()
    fp, rc = tables(P, T)
    # cross-checks against existing results (stop before writing anything if one fails)
    ign = pd.read_csv(EXTRA / "ignored_region_effect.csv").set_index(["model", "condition"])
    small = pd.read_csv(EXTRA / "small_box_counts.csv")
    small = small[small.protocol.str.startswith("box protocol") & (small.condition == "all")].iloc[0]
    _, pairs = pickle.loads(Path("results/finetune/records/labels/C2_cctv_640.pkl").read_bytes())
    allrow = lambda df, m: df[(df.model == m) & (df.condition == "all") & (df["size"] == "all")].iloc[0]
    ok = True
    print("\nCross-checks")
    for m in ("C2_cctv_640", "E0_yolov8n_zeroshot_640"):
        a, b = int(allrow(fp, m).n_pred), int(ign.loc[(m, "all"), "preds_conf025_after"])
        print(f"a) {m}: predictions >= 0.25 after IoA filter {a:,} vs ignored_region_effect.csv {b:,} -> {'OK' if a == b else 'MISMATCH'}")
        ok &= a == b
    lp = int((pairs.pred != "missed").sum())
    print(f"b) C2 TP on evaluate_labels' GT ({len(pairs):,} boxes): {checks['tp_label_gt']:,} vs found + misnamed {lp:,} -> "
          f"{'OK' if checks['tp_label_gt'] == lp else 'MISMATCH'}; main-table TP (load_gt GT) {int(allrow(fp, 'C2_cctv_640').tp):,}")
    ok &= checks["tp_label_gt"] == lp
    for m in MODELS:
        g = rc[(rc.model == m) & (rc.condition == "all")].set_index("size")
        ga, gs = int(g.loc["all", "n_gt"]), int(g.loc["small", "n_gt"])
        good = ga == 62943 == small.gt_boxes_scored and gs == 2766 == small.gt_small_scored
        print(f"c) {m}: GT {ga:,} (expect 62,943), small GT {gs:,} (expect 2,766) -> {'OK' if good else 'MISMATCH'}")
        ok &= good
    # internal consistency
    assert (fp.tp + fp.fp == fp.n_pred).all() and (fp.fp == fp.fp_duplicate + fp.fp_localisation + fp.fp_background).all()
    for (m, c), g in fp.groupby(["model", "condition"]):
        assert g[g["size"] != "all"][["n_pred", "tp", "fp"]].sum().tolist() == g[g["size"] == "all"][["n_pred", "tp", "fp"]].iloc[0].tolist()
        r = rc[(rc.model == m) & (rc.condition == c) & (rc["size"] == "all")].iloc[0]
        assert r.n_found == g[g["size"] == "all"].tp.iloc[0]
    if not ok:
        raise SystemExit("STOP: a cross-check failed; nothing written")
    fp.to_csv(EXTRA / "fp_breakdown.csv", index=False)
    rc.to_csv(EXTRA / "recall_by_size.csv", index=False)
    print("wrote", EXTRA / "fp_breakdown.csv", "and", EXTRA / "recall_by_size.csv")
    plot(fp)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(fp[fp["size"] == "all"].to_string(index=False))
    print(rc.pivot_table(index=["model", "condition"], columns="size", values="recall").to_string())


if __name__ == "__main__":
    main()
