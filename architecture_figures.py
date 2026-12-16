"""Paper-style architecture figures for YOLOv8n and YOLO11n.

Draws backbone / neck / head with 3-D blocks, plus detail panels for the main modules
(Conv, C2f or C3k2, SPPF, C2PSA, Detect). Every channel and resolution label is read
from the real model with forward hooks, so the figure cannot drift from the weights.

A second figure, draw_volumes(), shows the backbone as feature-map volumes (the classic
YOLOv1-paper style): how the image shrinks from 640x640 to 20x20 while the channels grow.

Usage:
    python architecture_figures.py                      # all four figures -> results/finetune/
    from architecture_figures import draw_architecture, draw_volumes   # inside the notebook
    draw_architecture("yolov8n.pt", "YOLOv8n", OUT)
    draw_volumes("yolov8n.pt", "YOLOv8n", OUT)
"""
from pathlib import Path
import math
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D
from ultralytics import YOLO

COL = dict(conv="#b9f0a8", c2f="#fdd57e", sppf="#ead7f7", c2psa="#9fd0f7", concat="#f58a8a",
           up="#a8eef8", detect="#e9a3f2", split="#fff27a", pool="#6f93d6", plain="#ffffff",
           backbone="#fffae0", neck="#efe6f8", head="#fcebd3", detail="#dcedf3", detail2="#fbe7dc")


# ----------------------------------------------------------------------------- shapes
def _shade(hex_colour, f):
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def prism(ax, cx, cy, text, colour, w=3.0, h=10.0, d=1.0, fs=9):
    """3-D block like the usual YOLO figures; the label is written letter by letter."""
    x0, y0 = cx - w / 2, cy - h / 2
    dy = d * 0.9
    ax.add_patch(Polygon([(x0, y0 + h), (x0 + d, y0 + h + dy), (x0 + w + d, y0 + h + dy), (x0 + w, y0 + h)],
                         fc=_shade(colour, 0.93), ec="k", lw=0.7, zorder=3))
    ax.add_patch(Polygon([(x0 + w, y0), (x0 + w + d, y0 + dy), (x0 + w + d, y0 + h + dy), (x0 + w, y0 + h)],
                         fc=_shade(colour, 0.8), ec="k", lw=0.7, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, h, fc=colour, ec="k", lw=0.7, zorder=3))
    ax.text(cx, cy, "\n".join(text), ha="center", va="center", fontsize=fs, linespacing=1.05, zorder=4)
    return dict(l=(x0, cy), r=(x0 + w, cy), t=(cx, y0 + h), b=(cx, y0), w=w, h=h, d=d)


def ellipse(ax, cx, cy, text, colour, w=7.0, h=4.4, fs=9):
    ax.add_patch(Ellipse((cx, cy), w, h, fc=colour, ec="none", zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4)
    return dict(l=(cx - w / 2, cy), r=(cx + w / 2, cy), t=(cx, cy + h / 2), b=(cx, cy - h / 2), w=w, h=h, d=0)


def rbox(ax, cx, cy, text, colour, w=7.0, h=3.6, fs=8.5, ec="none", bold=False):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.6",
                                fc=colour, ec=ec, lw=0.7, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4, weight="bold" if bold else "normal")
    return dict(l=(cx - w / 2, cy), r=(cx + w / 2, cy), t=(cx, cy + h / 2), b=(cx, cy - h / 2), w=w, h=h, d=0)


def diamond(ax, cx, cy, text, colour, w=5.0, h=3.6, fs=8):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         fc=colour, ec="none", zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4)
    return dict(l=(cx - w / 2, cy), r=(cx + w / 2, cy), t=(cx, cy + h / 2), b=(cx, cy - h / 2), w=w, h=h, d=0)


def cylinder(ax, cx, cy, text, colour, w=8.0, h=4.6, fs=9.5):
    e = 1.1
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=colour, ec="none", zorder=3))
    ax.add_patch(Ellipse((cx, cy - h / 2), w, e, fc=colour, ec="k", lw=0.7, zorder=3))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2, cy + h / 2], "k", lw=0.7, zorder=4)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2, cy + h / 2], "k", lw=0.7, zorder=4)
    ax.add_patch(Ellipse((cx, cy + h / 2), w, e, fc=_shade(colour, 0.92), ec="k", lw=0.7, zorder=4))
    ax.text(cx, cy - 0.2, text, ha="center", va="center", fontsize=fs, zorder=5)
    return dict(l=(cx - w / 2, cy), r=(cx + w / 2, cy), t=(cx, cy + h / 2 + e / 2), b=(cx, cy - h / 2 - e / 2),
                w=w, h=h, d=0)


def panel(ax, x0, y0, x1, y1, colour, title=None, where="tr", dashed=True):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=colour, ec="#555555", lw=1.1, ls=(0, (5, 3)) if dashed else "-", zorder=1))
    if title:
        x = x1 - 0.8 if "r" in where else x0 + 0.8
        y = y1 - 0.9 if "t" in where else y0 + 0.9
        ax.text(x, y, title, ha="right" if "r" in where else "left", va="top" if "t" in where else "bottom",
                fontsize=11, weight="bold", zorder=5)


def route(ax, pts, lw=1.0):
    """Orthogonal connector; the arrow head is on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color="k", lw=lw, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=6,
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="k", shrinkA=0, shrinkB=0, mutation_scale=11))


def link(ax, a, b, lw=1.0):
    route(ax, [a, b], lw)


def shape_label(ax, x, y, s, ha="center", va="top", fs=6.8):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color="#333333", zorder=5, linespacing=1.0)


# ----------------------------------------------------------------------------- model facts
def read_model(weights, imgsz=640):
    yolo = YOLO(weights)
    net = yolo.model.float().eval().cpu()
    shapes = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, k=k: shapes.__setitem__(k, tuple(o.shape[1:]) if torch.is_tensor(o) else None))
             for k, m in enumerate(net.model)]
    with torch.no_grad():
        net(torch.zeros(1, 3, imgsz, imgsz))
    for h in hooks:
        h.remove()
    kinds = [m.type.split(".")[-1] for m in net.model]
    params = sum(p.numel() for p in net.parameters())
    det = net.model[-1]
    return dict(kinds=kinds, shapes=shapes, params=params, nc=det.nc, reg_max=det.reg_max, modules=list(net.model),
                n_backbone=len(net.yaml["backbone"]), sources=[m.f for m in net.model],
                box_ch=det.cv2[0][-1].out_channels, cls_hidden=det.cv3[0][-1].in_channels)


def fmt(shape):
    c, h, w = shape                      # PyTorch order; the labels use H×W×C like the rest of the report
    return f"{h}×{w}×{c}"


# ----------------------------------------------------------------------------- main figure
def draw_architecture(weights, name, out_dir, input_image=None, imgsz=640):
    M = read_model(weights, imgsz)
    kinds, S, nb = M["kinds"], M["shapes"], M["n_backbone"]
    is11 = "C2PSA" in kinds
    block = "C3k2" if is11 else "C2f"
    assert kinds[nb:nb + 6] == ["Upsample", "Concat", block, "Upsample", "Concat", block], kinds
    assert kinds[nb + 6:nb + 13] == ["Conv", "Concat", block, "Conv", "Concat", block, "Detect"], kinds

    fig = plt.figure(figsize=(16, 17.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(-2, 102); ax.axis("off")
    colour_of = {"Conv": COL["conv"], "C2f": COL["c2f"], "C3k2": COL["c2f"], "SPPF": COL["sppf"], "C2PSA": COL["c2psa"]}

    ax.text(50, 100.6, f"{name} architecture ({M['params'] / 1e6:.2f} M parameters, input {imgsz}×{imgsz}, "
                       f"{M['nc']} classes in the Detect head)", ha="center", va="center", fontsize=14, weight="bold")

    # --- input
    panel(ax, 1, 79, 12.5, 97.5, "#ffffff", None)
    if input_image and Path(input_image).exists():
        img = cv2.cvtColor(cv2.imread(str(input_image)), cv2.COLOR_BGR2RGB)
        ax.imshow(img, extent=[2, 11.5, 85.2, 90.8], zorder=3, aspect="auto")
    else:
        ax.add_patch(Rectangle((2, 85.2), 9.5, 5.6, fc="#cccccc", zorder=3))
    ax.text(6.75, 82.2, f"Input\n{imgsz}×{imgsz}×3", ha="center", va="center", fontsize=10, weight="bold")

    # --- backbone
    panel(ax, 14, 78, 99, 97.5, COL["backbone"], "Backbone", where="br")
    xs = [18 + k * (93 - 18) / (nb - 1) for k in range(nb)]
    BB = []
    for k in range(nb):
        BB.append(prism(ax, xs[k], 88, kinds[k], colour_of[kinds[k]], h=10 if len(kinds[k]) < 5 else 11.5))
        shape_label(ax, xs[k] + 0.5, 95.6, f"L{k}: " + fmt(S[k]).replace("\n", " · "), va="bottom", fs=6.3)
    route(ax, [(12.5, 88), BB[0]["l"]])
    for k in range(nb - 1):
        link(ax, BB[k]["r"], BB[k + 1]["l"])
    p3, p4 = 4, 6                                   # backbone outputs used by the neck (P3/8, P4/16); P5 = last layer

    # --- neck: top row (top-down, right to left) and bottom row (bottom-up, left to right)
    panel(ax, 1, 44.5, 99, 76, COL["neck"], "Neck", where="br")
    yt, yb = 67, 52
    i = nb
    UP1 = rbox(ax, 93, yt, "Upsample", COL["up"])
    CAT1 = ellipse(ax, 80, yt, "Concat", COL["concat"])
    BA = prism(ax, 67, yt, block, COL["c2f"])
    UP2 = rbox(ax, 53, yt, "Upsample", COL["up"])
    CAT2 = ellipse(ax, 40, yt, "Concat", COL["concat"])
    BB_ = prism(ax, 24, yt, block, COL["c2f"])
    CV1 = prism(ax, 31, yb, "Conv", COL["conv"])
    CAT3 = ellipse(ax, 42, yb, "Concat", COL["concat"])
    BC = prism(ax, 54, yb, block, COL["c2f"])
    CV2 = prism(ax, 66, yb, "Conv", COL["conv"])
    CAT4 = ellipse(ax, 78, yb, "Concat", COL["concat"])
    BD = prism(ax, 90, yb, block, COL["c2f"])
    neck = [UP1, CAT1, BA, UP2, CAT2, BB_, CV1, CAT3, BC, CV2, CAT4, BD]
    for j, node in enumerate(neck):
        k = i + j
        if node["d"]:                                   # prisms: label right of the bottom corner
            shape_label(ax, node["r"][0] + node["d"] + 0.3, node["b"][1] + 0.2, f"L{k}\n" + fmt(S[k]), ha="left", va="bottom")
        else:
            shape_label(ax, node["b"][0], node["b"][1] - 0.35, f"L{k}: " + fmt(S[k]).replace("\n", " · "))
    # top row arrows (right to left)
    for a, b in [(UP1, CAT1), (CAT1, BA), (BA, UP2), (UP2, CAT2), (CAT2, BB_)]:
        link(ax, a["l"], b["r"])
    # bottom row arrows (left to right)
    for a, b in [(CV1, CAT3), (CAT3, BC), (BC, CV2), (CV2, CAT4), (CAT4, BD)]:
        link(ax, a["r"], b["l"])
    # backbone -> neck
    route(ax, [BB[nb - 1]["b"], UP1["t"]])                                               # P5 -> upsample
    route(ax, [(BB[p4]["b"][0], BB[p4]["b"][1]), (BB[p4]["b"][0], 77), (CAT1["t"][0], 77), CAT1["t"]])   # P4
    route(ax, [(BB[p3]["b"][0], BB[p3]["b"][1]), (BB[p3]["b"][0], 77), (CAT2["t"][0], 77), CAT2["t"]])   # P3
    xr = 97.6
    route(ax, [BB[nb - 1]["r"], (xr, 88), (xr, 60.6), (CAT4["t"][0], 60.6), CAT4["t"]])  # P5 skip
    route(ax, [BA["b"], (BA["b"][0], 59.6), (CAT3["t"][0], 59.6), CAT3["t"]])             # top-down P4 -> bottom-up
    route(ax, [(BB_["b"][0], yb), CV1["l"]])                                              # P3 out -> Conv

    # --- head
    panel(ax, 1, 32.5, 99, 42.5, COL["head"], "Head", where="br")
    D3 = cylinder(ax, 24, 37.3, f"Detect P3 (small vehicles)\nstride 8 · {S[i + 5][1]}×{S[i + 5][2]} grid", COL["detect"], w=15, h=4.4, fs=8.3)
    D4 = cylinder(ax, 54, 37.3, f"Detect P4 (medium)\nstride 16 · {S[i + 8][1]}×{S[i + 8][2]} grid", COL["detect"], w=15, h=4.4, fs=8.3)
    D5 = cylinder(ax, 90, 37.3, f"Detect P5 (large, e.g. buses)\nstride 32 · {S[i + 11][1]}×{S[i + 11][2]} grid", COL["detect"], w=15, h=4.4, fs=8.3)
    route(ax, [BB_["b"], D3["t"]])
    route(ax, [BC["b"], D4["t"]])
    route(ax, [BD["b"], D5["t"]])

    # --- detail panels
    if is11:
        detail_c3k2(ax, 1, 1, 30, 31)
        detail_c2psa(ax, 31, 1, 54, 31)
        detail_sppf(ax, 55, 16.5, 99, 31)
        detail_detect(ax, 55, 1, 99, 15.5, M, depthwise=True)
        foot = ("Conv = Conv2d + BatchNorm2d + SiLU (stride 2 halves height and width). Labels: layer index and output size, "
                "height × width × channels. C3k2 is used with n = 1 in YOLO11n; C3k inside it only where the yaml sets c3k=True (layers 6, 8, 22).")
    else:
        detail_conv(ax, 1, 1, 24, 31)
        detail_c2f(ax, 25, 1, 54, 31)
        detail_sppf(ax, 55, 16.5, 99, 31)
        detail_detect(ax, 55, 1, 99, 15.5, M, depthwise=False)
        foot = ("Labels: layer index and output size, height × width × channels. "
                "C2f repeats n = 1 (layers 2, 8) or 2 (layers 4, 6) bottlenecks in YOLOv8n; neck C2f blocks have no shortcut.")
    ax.text(50, -1.0, foot, ha="center", va="center", fontsize=8.5, color="#333333")

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"architecture_paper_{name.lower()}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- detail panels
def detail_conv(ax, x0, y0, x1, y1):
    panel(ax, x0, y0, x1, y1, COL["detail"], "Conv and Bottleneck", where="tl", dashed=False)
    cx = (x0 + x1) / 2
    a = rbox(ax, cx, y1 - 6.0, "Conv2d (k×k, stride s)", COL["conv"], w=17, h=3.0, ec="k")
    b = rbox(ax, cx, y1 - 10.2, "BatchNorm2d", COL["plain"], w=17, h=3.0, ec="k")
    c = rbox(ax, cx, y1 - 14.4, "SiLU", COL["plain"], w=17, h=3.0, ec="k")
    link(ax, a["b"], b["t"]); link(ax, b["b"], c["t"])
    ax.text(cx, y1 - 17.4, "= one 'Conv' block (stride 2 halves H and W)", ha="center", fontsize=7, color="#444444")
    ax.text(x0 + 0.8, y0 + 11.2, "Bottleneck (inside C2f)", ha="left", fontsize=9, weight="bold")
    yb = y0 + 4.0
    p = rbox(ax, cx - 4.3, yb, "Conv 3×3", COL["conv"], w=7.5, h=2.8, ec="k")
    q = rbox(ax, cx + 4.3, yb, "Conv 3×3", COL["conv"], w=7.5, h=2.8, ec="k")
    link(ax, p["r"], q["l"])
    ax.text(x1 - 1.4, yb, "⊕", ha="center", va="center", fontsize=13, zorder=5)
    link(ax, q["r"], (x1 - 2.2, yb))
    route(ax, [(x0 + 0.8, yb), p["l"]])
    route(ax, [(x0 + 1.6, yb), (x0 + 1.6, yb + 3.6), (x1 - 1.4, yb + 3.6), (x1 - 1.4, yb + 0.9)], lw=0.9)
    ax.text(cx, yb + 3.9, "shortcut (backbone C2f only)", ha="center", va="bottom", fontsize=7, color="#444444")


def _split_concat(ax, x0, x1, y, yl, inner_label, concat_note="Concat (2+n chunks)"):
    """C2f-style block: Conv 1x1 -> split in two -> n inner blocks -> concat every chunk -> Conv 1x1."""
    w = x1 - x0
    c1 = prism(ax, x0 + 2.8, y, "Conv", COL["conv"], w=2.4, h=8, d=0.8, fs=7.5)
    sp = diamond(ax, x0 + 0.24 * w, y, "Split", COL["split"], w=5.2, h=3.4, fs=7.5)
    link(ax, c1["r"], sp["l"])
    bx = [x0 + 0.42 * w, x0 + 0.55 * w]
    blocks = [prism(ax, bxi, y, "", COL["pool"], w=2.3, h=8, d=0.8) for bxi in bx]
    ax.text((bx[0] + bx[-1]) / 2 + 0.4, y + 5.6, inner_label, ha="center", fontsize=7.2)
    link(ax, sp["r"], blocks[0]["l"])
    ax.text((blocks[0]["r"][0] + blocks[1]["l"][0]) / 2 + 0.4, y, "···", ha="center", va="center", fontsize=9, zorder=5)
    cat = ellipse(ax, x0 + 0.76 * w, y, "Concat", COL["concat"], w=6.0, h=3.8, fs=8)
    route(ax, [blocks[-1]["r"], cat["l"]])
    c2 = prism(ax, x1 - 2.8, y, "Conv", COL["conv"], w=2.4, h=8, d=0.8, fs=7.5)
    link(ax, cat["r"], c2["l"])
    route(ax, [sp["b"], (sp["b"][0], yl), (cat["b"][0], yl), cat["b"]])
    for b in blocks:
        route(ax, [(b["r"][0] + b["d"] / 2, b["b"][1]), (b["r"][0] + b["d"] / 2, yl)], lw=0.9)
    ax.text(cat["b"][0] + 3.5, yl - 0.3, concat_note, ha="center", va="top", fontsize=6.8)


def detail_c2f(ax, x0, y0, x1, y1):
    panel(ax, x0, y0, x1, y1, COL["detail"], "C2f", where="tl", dashed=False)
    _split_concat(ax, x0, x1, (y0 + y1) / 2 + 1.5, y0 + 5.0, "n × Bottleneck")


def detail_c3k2(ax, x0, y0, x1, y1):
    panel(ax, x0, y0, x1, y1, COL["detail"], "C3k2", where="tl", dashed=False)
    _split_concat(ax, x0, x1, y1 - 9.0, y1 - 15.3, "n × (Bottleneck or C3k)")
    # C3k inset: two parallel 1x1 branches, one through 2 bottlenecks, then concat and 1x1
    ax.plot([x0 + 0.8, x1 - 0.8], [y0 + 11.6, y0 + 11.6], color="#999999", lw=0.6, ls=":")
    ax.text(x0 + 0.8, y0 + 10.9, "C3k (used when c3k=True)", fontsize=8.5, weight="bold", va="top")
    ya, yb = y0 + 6.6, y0 + 2.6
    ym = (ya + yb) / 2
    a1 = rbox(ax, x0 + 5.2, ya, "Conv 1×1", COL["conv"], w=6.0, h=2.6, fs=7, ec="k")
    a2 = rbox(ax, x0 + 12.6, ya, "2 × Bottleneck", COL["pool"], w=7.2, h=2.6, fs=6.8, ec="k")
    b1 = rbox(ax, x0 + 5.2, yb, "Conv 1×1", COL["conv"], w=6.0, h=2.6, fs=7, ec="k")
    cat = ellipse(ax, x0 + 19.2, ym, "Concat", COL["concat"], w=4.8, h=3.0, fs=7)
    c3 = rbox(ax, x0 + 25.3, ym, "Conv 1×1", COL["conv"], w=5.6, h=2.6, fs=7, ec="k")
    link(ax, a1["r"], a2["l"])
    route(ax, [a2["r"], (cat["t"][0], ya), cat["t"]])
    route(ax, [b1["r"], (cat["b"][0], yb), cat["b"]])
    link(ax, cat["r"], c3["l"])
    route(ax, [(x0 + 0.6, ym), (x0 + 1.4, ym), (x0 + 1.4, ya), a1["l"]], lw=0.9)
    route(ax, [(x0 + 1.4, ym), (x0 + 1.4, yb), b1["l"]], lw=0.9)


def detail_c2psa(ax, x0, y0, x1, y1):
    panel(ax, x0, y0, x1, y1, COL["detail"], "C2PSA (YOLO11 only)", where="tl", dashed=False)
    cx = (x0 + x1) / 2
    c1 = rbox(ax, cx, y1 - 4.8, "Conv 1×1", COL["conv"], w=9, h=2.6, fs=7.5, ec="k")
    sp = diamond(ax, cx, y1 - 8.6, "Split", COL["split"], w=5.6, h=3.0, fs=7.5)
    link(ax, c1["b"], sp["t"])
    # right half of the channels: PSABlock (attention + FFN, each with a residual); left half: unchanged
    xr = cx + 3.4
    y_at, y_p1, y_ff, y_p2 = y1 - 13.4, y1 - 16.6, y1 - 19.4, y1 - 22.2
    at = rbox(ax, xr, y_at, "Attention\n(multi-head,\n+ DW 3×3 pos. enc.)", COL["c2psa"], w=11, h=4.0, fs=6.6, ec="k")
    ff = rbox(ax, xr, y_ff, "FFN: Conv 1×1 ×2", COL["c2psa"], w=11, h=2.6, fs=6.8, ec="k")
    for yp in (y_p1, y_p2):
        ax.text(xr, yp, "⊕", ha="center", va="center", fontsize=12, zorder=5)
    route(ax, [sp["r"], (xr, sp["r"][1]), at["t"]])
    link(ax, at["b"], (xr, y_p1 + 0.7))
    link(ax, (xr, y_p1 - 0.7), ff["t"])
    link(ax, ff["b"], (xr, y_p2 + 0.7))
    xs = xr + 6.4                                                     # residual connections
    route(ax, [(xr, sp["r"][1] - 0.6 - 0.9), (xs, sp["r"][1] - 1.5), (xs, y_p1), (xr + 0.7, y_p1)], lw=0.8)
    route(ax, [(xr, y_p1 - 1.0), (xs, y_p1 - 1.0), (xs, y_p2), (xr + 0.7, y_p2)], lw=0.8)
    ax.text(x1 - 0.6, sp["r"][1] + 0.8, "PSABlock ×n (n = 1)", ha="right", va="bottom", fontsize=6.8)
    yc = y0 + 3.4
    cat = ellipse(ax, x0 + 11.0, yc, "Concat", COL["concat"], w=5.6, h=3.0, fs=7.5)
    c2 = rbox(ax, x0 + 4.0, yc, "Conv 1×1", COL["conv"], w=6.2, h=2.6, fs=7, ec="k")
    route(ax, [(xr, y_p2 - 0.7), (xr, yc), cat["r"]])
    route(ax, [sp["l"], (x0 + 2.0, sp["l"][1]), (x0 + 2.0, yc + 3.6), (cat["t"][0], yc + 3.6), cat["t"]])
    link(ax, cat["l"], c2["r"])
    ax.text(x0 + 2.6, y_at, "half of the\nchannels\npass\nunchanged", fontsize=6.5, color="#444444", va="center")


def detail_sppf(ax, x0, y0, x1, y1):
    panel(ax, x0, y0, x1, y1, COL["detail"], "SPPF", where="tl", dashed=False)
    y = (y0 + y1) / 2 - 0.2
    w = x1 - x0
    c1 = prism(ax, x0 + 5, y, "Conv", COL["conv"], w=2.4, h=6.5, d=0.8, fs=7.5)
    pools = [prism(ax, x0 + w * f, y, "", COL["pool"], w=2.3, h=6.5, d=0.8) for f in (0.25, 0.38, 0.51)]
    cat = ellipse(ax, x0 + 0.72 * w, y, "Concat", COL["concat"], w=7, h=3.8, fs=8)
    c2 = prism(ax, x1 - 4, y, "Conv", COL["conv"], w=2.4, h=6.5, d=0.8, fs=7.5)
    link(ax, c1["r"], pools[0]["l"])
    for a, b in zip(pools, pools[1:]):
        link(ax, a["r"], b["l"])
    link(ax, pools[-1]["r"], cat["l"])
    link(ax, cat["r"], c2["l"])
    yl = y0 + 1.6
    xs0 = c1["r"][0] + 1.2
    route(ax, [(xs0, y), (xs0, yl), (cat["b"][0], yl), cat["b"]])
    for p in pools[:-1]:
        route(ax, [(p["r"][0] + p["d"] / 2 + 0.6, p["b"][1]), (p["r"][0] + p["d"] / 2 + 0.6, yl)], lw=0.9)
    ax.text((pools[0]["l"][0] + pools[-1]["r"][0]) / 2, y + 4.5, "3 × MaxPool2d 5×5 (stride 1, chained)",
            ha="center", fontsize=7.5)


def detail_detect(ax, x0, y0, x1, y1, M, depthwise):
    panel(ax, x0, y0, x1, y1, COL["detail2"], "Detect (one per scale, decoupled)", where="tl", dashed=False)
    ya, yb = y0 + (y1 - y0) * 0.62, y0 + (y1 - y0) * 0.22
    xin = x0 + 2.5
    xs = [x0 + 9.5, x0 + 18.5, x0 + 27.5, x0 + 37]
    a = [rbox(ax, xs[0], ya, "Conv 3×3", COL["conv"], w=7.5, h=2.8, fs=7.5, ec="k"),
         rbox(ax, xs[1], ya, "Conv 3×3", COL["conv"], w=7.5, h=2.8, fs=7.5, ec="k"),
         rbox(ax, xs[2], ya, f"Conv2d 1×1\n{M['box_ch']} = 4×{M['reg_max']}", COL["plain"], w=8.0, h=3.2, fs=7, ec="k"),
         rbox(ax, xs[3], ya, "DFL → box\nloss: CIoU + DFL", "#bff3ef", w=9.5, h=3.2, fs=7, ec="k")]
    first = "DWConv 3×3\n+ Conv 1×1" if depthwise else "Conv 3×3"
    b = [rbox(ax, xs[0], yb, first, COL["conv"], w=7.5, h=3.2 if depthwise else 2.8, fs=6.8 if depthwise else 7.5, ec="k"),
         rbox(ax, xs[1], yb, first, COL["conv"], w=7.5, h=3.2 if depthwise else 2.8, fs=6.8 if depthwise else 7.5, ec="k"),
         rbox(ax, xs[2], yb, f"Conv2d 1×1\n{M['nc']} classes", COL["plain"], w=8.0, h=3.2, fs=7, ec="k"),
         rbox(ax, xs[3], yb, "sigmoid → class\nloss: BCE", "#bff3ef", w=9.5, h=3.2, fs=7, ec="k")]
    for row in (a, b):
        for p, q in zip(row, row[1:]):
            link(ax, p["r"], q["l"])
    route(ax, [(x0 + 0.8, (ya + yb) / 2), (xin, (ya + yb) / 2), (xin, ya), a[0]["l"]])
    route(ax, [(xin, (ya + yb) / 2), (xin, yb), b[0]["l"]])
    ax.text(x1 - 0.8, y1 - 0.9, f"hidden width: box {M['box_ch']}, class {M['cls_hidden']}",
            ha="right", va="top", fontsize=6.8, color="#444444")


# ----------------------------------------------------------------------------- volume (YOLOv1-style) figure
def _describe(m, kind, shape):
    """One text line per layer, read from the module itself."""
    c = shape[0]
    if kind == "Conv":
        k, s = m.conv.kernel_size[0], m.conv.stride[0]
        return f"Conv {k}×{k} s{s} → {c}"
    if kind in ("C2f", "C3k2"):
        inner = type(m.m[0]).__name__
        n = len(m.m)
        return f"{kind} ×{n}" + (" (C3k)" if inner == "C3k" else "") + f" → {c}"
    if kind == "SPPF":
        k = m.m.kernel_size
        return f"SPPF (pool {k}×{k} ×3) → {c}"
    if kind == "C2PSA":
        return f"C2PSA (attention) → {c}"
    return f"{kind} → {c}"


def _letterbox_square(img, size=640, fill=114):
    h, w = img.shape[:2]
    r = size / max(h, w)
    img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), fill, np.uint8)
    top, left = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[top:top + img.shape[0], left:left + img.shape[1]] = img
    return out


def draw_volumes(weights, name, out_dir, input_image=None, imgsz=640, small_object_px=13):
    """Backbone as feature-map volumes. Side lengths use a log scale (a linear 640 vs 20 would be invisible)."""
    M = read_model(weights, imgsz)
    kinds, S, mods, nb = M["kinds"], M["shapes"], M["modules"], M["n_backbone"]

    # group backbone layers into stages by output resolution
    stages = [dict(size=imgsz, ch=3, lines=[f"Input (letterboxed)"], layers=[])]
    for k in range(nb):
        c, h, _ = S[k]
        if h != stages[-1]["size"]:
            stages.append(dict(size=h, ch=c, lines=[], layers=[]))
        stages[-1]["ch"] = c
        stages[-1]["layers"].append(k)
        stages[-1]["lines"].append(f"L{k} " + _describe(mods[k], kinds[k], S[k]))
    # which backbone layers feed the neck = the Concat sources + the last backbone layer
    feeds = {nb - 1}
    for k in range(nb, len(mods)):
        f = M["sources"][k]
        for src in (f if isinstance(f, list) else [f]):
            if src != -1 and src < nb:
                feeds.add(src)
    tags = {}
    for st in stages:
        for k in st["layers"]:
            if k in feeds:
                stride = imgsz // st["size"]
                tags[id(st)] = f"P{int(math.log2(stride))} → neck\nstride {stride} (from L{k})"

    side = lambda s: 1.05 * math.log2(s) - 1.9           # 640 -> 7.9, 20 -> 2.6  (log scale)
    thick = lambda c: 0.11 * math.log2(c) + 0.12          # 3 -> 0.29, 256 -> 1.0
    G_FRONT, G_TOP, G_SIDE = "#5cb85c", "#2e8b3e", "#cdeccb"

    fig, ax = plt.subplots(figsize=(18, 8.2))
    ax.set_aspect("equal"); ax.axis("off")
    x, y0 = 0.6, 0.0
    tops, prev_centre, MIN_GAP, LINE = [], None, 4.7, 0.42
    for j, st in enumerate(stages):
        h = side(st["size"]); t = thick(st["ch"])
        ox, oy = 0.42 * h, 0.30 * h                       # W dimension recedes up-left
        x += ox
        if prev_centre is not None:                        # keep the text columns from overlapping
            x = max(x, prev_centre + MIN_GAP - t / 2 + ox / 2)
        centre = x + t / 2 - ox / 2
        prev_centre = centre
        side_face = Polygon([(x, y0), (x, y0 + h), (x - ox, y0 + h + oy), (x - ox, y0 + oy)],
                            fc=G_SIDE, ec="#3d7d3d", lw=0.8, zorder=2)
        ax.add_patch(side_face)
        if j == 0 and input_image is not None and Path(input_image).exists():
            img = _letterbox_square(cv2.cvtColor(cv2.imread(str(input_image)), cv2.COLOR_BGR2RGB), 320)
            im = ax.imshow(img, extent=(0, 1, 0, 1), zorder=2.5, alpha=0.9)
            im.set_transform(Affine2D(np.array([[ox, 0, x - ox], [-oy, h, y0 + oy], [0, 0, 1]])) + ax.transData)
            im.set_clip_path(side_face)
        ax.add_patch(Polygon([(x, y0 + h), (x + t, y0 + h), (x + t - ox, y0 + h + oy), (x - ox, y0 + h + oy)],
                             fc=G_TOP, ec="#1f5f2a", lw=0.8, zorder=3))
        ax.add_patch(Rectangle((x, y0), t, h, fc=G_FRONT, ec="#1f5f2a", lw=0.8, zorder=3))
        # sizes: red H and W, black channels
        ax.text(x - ox - 0.15, y0 + oy + h, f"{st['size']}", color="#d62728", ha="right", va="center", fontsize=10, weight="bold")
        ax.text(x - 0.15, y0 + 0.15, f"{st['size']}", color="#d62728", ha="right", va="bottom", fontsize=10, weight="bold")
        ax.text(x + t / 2, y0 - 0.25, f"{st['ch']}", ha="center", va="top", fontsize=10.5, weight="bold")
        # kernel cube on the face: the 3x3 stride-2 Conv that produces the next stage
        if j + 1 < len(stages):
            nxt = mods[stages[j + 1]["layers"][0]]
            kk = nxt.conv.kernel_size[0]
            ks = 0.55
            kx, ky = x - 0.45 * ox, y0 + 0.40 * h + 0.45 * oy
            ax.add_patch(Polygon([(kx, ky), (kx, ky + ks), (kx - 0.42 * ks, ky + ks + 0.3 * ks), (kx - 0.42 * ks, ky + 0.3 * ks)],
                                 fc="#8fe08a", ec="#2e8b3e", lw=0.7, zorder=4))
            ax.add_patch(Polygon([(kx, ky + ks), (kx + 0.9 * ks, ky + ks), (kx + 0.9 * ks - 0.42 * ks, ky + 1.3 * ks),
                                  (kx - 0.42 * ks, ky + 1.3 * ks)], fc="#5fcf5a", ec="#2e8b3e", lw=0.7, zorder=4))
            ax.add_patch(Rectangle((kx, ky), 0.9 * ks, ks, fc="#7ee07a", ec="#2e8b3e", lw=0.7, zorder=4))
            ax.text(kx - 0.5 * ks, ky + 0.5 * ks, str(kk), ha="right", va="center", fontsize=8.5, weight="bold", zorder=5)
            ax.text(kx + 0.45 * ks, ky - 0.08, str(kk), ha="center", va="top", fontsize=8.5, weight="bold", zorder=5)
        # layer list under the volume
        ax.text(centre, y0 - 1.0, "\n".join(st["lines"]), ha="center", va="top", fontsize=8.6,
                weight="bold", linespacing=1.45)
        if id(st) in tags:
            ax.text(centre, y0 + h + oy + 0.35, tags[id(st)], ha="center", va="bottom", fontsize=8.8,
                    color="#1f4e9a", weight="bold")
        # how wide a small vehicle is on this grid
        cells = small_object_px / (imgsz / st["size"])
        if j > 0:
            ax.text(centre, y0 - 1.15 - LINE * len(st["lines"]),
                    f"{small_object_px} px car ≈ {cells:.1f} cell{'s' if cells >= 1.05 else ''}",
                    ha="center", va="top", fontsize=8, style="italic", color="#d62728" if cells < 1 else "#555555")
        tops.append(y0 + h + oy)
        x += t + 1.35

    ax.annotate("", xy=(x + 0.2, y0 + 1.3), xytext=(x - 1.2, y0 + 1.3),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#1f4e9a"))
    ax.text(x + 0.35, y0 + 1.3, "neck + 3 detect\nheads (P3, P4, P5)", va="center", fontsize=9.5, color="#1f4e9a", weight="bold")
    ax.set_xlim(0, x + 3.3)
    y_foot = y0 - 1.9 - LINE * max(len(st["lines"]) for st in stages)
    ax.set_ylim(y_foot - 0.9, max(tops) + 1.6)
    ax.text((x + 3.3) / 2, max(tops) + 1.25, f"{name} backbone: feature-map volumes at {imgsz}×{imgsz} input "
            f"({M['params'] / 1e6:.2f} M parameters in the whole model)", ha="center", fontsize=14, weight="bold")
    ax.text(0.2, y_foot, "Red: height = width of the feature map. Black: channels. Box sides use a log scale "
            "(to scale, the 20×20 map would be 1/32 of the input).\nSmall cube: the 3×3 stride-2 Conv that produces "
            f"the next volume. Blue: maps passed to the neck. Italic: width of a {small_object_px} px vehicle in grid cells.",
            fontsize=9, color="#333333", va="top")
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"backbone_volumes_{name.lower()}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    out = root / "results" / "finetune"
    frame = root / "data/ua-detrac/DETRAC-Images/DETRAC-Images/MVI_40771/img00451.jpg"
    for w, n in [("yolov8n.pt", "YOLOv8n"), ("yolo11n.pt", "YOLO11n")]:
        if len(sys.argv) > 1 and n.lower() not in [a.lower() for a in sys.argv[1:]]:
            continue
        print(draw_architecture(w, n, out, input_image=frame))
        print(draw_volumes(w, n, out, input_image=frame))
