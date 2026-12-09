"""Phase 2 figures: detection dataset, training history, per-class evaluation, comparison, OCR.

Every statistics figure goes through ``panels.emit`` (full figure + solo / 2 / 3 / 4-panel layouts).
Image figures (ground-truth samples, class crops, prediction galleries) use large cells.
Box colours: one fixed colour per part class (CLASS_COLORS, same order as CLASS_NAMES) in every image.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.photocards import CLASS_NAMES
from ..eval import det_metrics as DM
from .panels import Panel, emit
from .plots import _bars, _image_grid
from .style import AXIS, INK, INK2, SEQ_CMAP, SERIES, TEST_C, TRAIN_C, VAL_C, series_color

CLASS_COLORS = SERIES + ["#00a3c4", "#a35c00", "#8a8a00"]
SPLIT_C = {"train": TRAIN_C, "val": VAL_C, "test": TEST_C}


# ------------------------------------------------------------------ drawing boxes on images
def _font(size: int):
    from PIL import ImageFont

    try:
        import matplotlib.font_manager as fm

        return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def draw_boxes(im, boxes: pd.DataFrame, max_side: int = 1100, show_score: bool = False):
    """PIL image with class-coloured boxes + labels. boxes in pixel xyxy of `im` (cls[, score])."""
    from PIL import ImageDraw

    im = im.copy()
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)))
    d = ImageDraw.Draw(im)
    lw = max(2, int(round(max(im.size) / 320)))
    f = _font(max(12, int(max(im.size) / 55)))
    for r in boxes.itertuples(index=False):
        c = int(r.cls)
        col = CLASS_COLORS[c % len(CLASS_COLORS)]
        x1, y1, x2, y2 = (v * s for v in (r.x1, r.y1, r.x2, r.y2))
        d.rectangle((x1, y1, x2, y2), outline=col, width=lw)
        label = CLASS_NAMES[c] + (f" {r.score:.2f}" if show_score and hasattr(r, "score") else "")
        tb = d.textbbox((0, 0), label, font=f)
        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 6
        ty = y1 - th if y1 - th >= 0 else y1
        d.rectangle((x1, ty, x1 + tw, ty + th), fill=col)
        d.text((x1 + 3, ty + 2), label, fill="white", font=f)
    return im


def _boxplot(a, data, labels):
    """Horizontal box plot (matplotlib >= 3.9 renamed labels -> tick_labels)."""
    data = [d if len(d) else [np.nan] for d in data]
    kw = dict(vert=False, widths=0.55, showfliers=False, medianprops={"color": series_color(1), "lw": 2},
              boxprops={"color": INK2}, whiskerprops={"color": INK2}, capprops={"color": INK2})
    try:
        a.boxplot(data, tick_labels=labels, **kw)
    except TypeError:
        a.boxplot(data, labels=labels, **kw)


def _class_labels(pc: pd.DataFrame) -> list[str]:
    return [f"{c} (n={int(n)})" for c, n in zip(pc["class"], pc.n_gt)]


# ------------------------------------------------------------------ dataset
def plot_det_dataset(images: pd.DataFrame, boxes: pd.DataFrame, co: pd.DataFrame, out: Path, show=False):
    names = list(CLASS_NAMES)
    splits = ["train", "val", "test"]
    inst = boxes.groupby(["name", "split"]).size().unstack(fill_value=0).reindex(index=names, columns=splits,
                                                                                  fill_value=0)
    h = 0.38 * len(names) + 1.2

    def instances(a):
        left = np.zeros(len(names))
        for s in splits:
            a.barh(names, inst[s], left=left, color=SPLIT_C[s], label=s, height=0.62, edgecolor="white", linewidth=1)
            left += inst[s].to_numpy()
        for i, v in enumerate(left):
            a.text(v, i, f" {int(v)}", va="center", fontsize=8, color=INK2)
        a.invert_yaxis()
        a.set_xscale("symlog", linthresh=10)
        a.set_xlabel("instances (symlog)")
        a.legend(loc="lower right")
        a.grid(axis="y", visible=False)

    pres = boxes.groupby("name").image_id.nunique().reindex(names, fill_value=0) / max(len(images), 1) * 100

    def presence(a):
        a.barh(names, pres, color=series_color(0), height=0.62)
        for i, v in enumerate(pres):
            a.text(v, i, f" {v:.0f}%", va="center", fontsize=8, color=INK2)
        a.invert_yaxis()
        a.set_xlim(0, 115)
        a.set_xlabel("% of images containing the class")
        a.grid(axis="y", visible=False)

    def per_image(a):
        n = images.n_boxes
        a.hist(n, bins=np.arange(n.min(), n.max() + 2) - 0.5, color=series_color(0), edgecolor="white")
        a.axvline(n.median(), color=INK2, ls="--", lw=1)
        a.text(n.median(), a.get_ylim()[1] * 0.95, f" median {n.median():.0f}", color=INK2, fontsize=8)
        a.set(xlabel="boxes per image", ylabel="images")

    def dist(col, xlabel, logx=True):
        def draw(a):
            data = [boxes.loc[boxes.name == n, col].to_numpy() for n in names]
            _boxplot(a, data, names)
            a.invert_yaxis()
            if logx:
                a.set_xscale("log")
            a.set_xlabel(xlabel)
            a.grid(axis="y", visible=False)
        return draw

    bx = boxes.assign(aspect=(boxes.x2 - boxes.x1) / np.maximum(boxes.y2 - boxes.y1, 1e-6))
    sz = boxes.groupby(["name", "size"]).size().unstack(fill_value=0).reindex(index=names, columns=["small", "medium", "large"],
                                                                              fill_value=0)

    def sizes(a):
        left = np.zeros(len(names))
        for j, s in enumerate(["small", "medium", "large"]):
            a.barh(names, sz[s], left=left, color=series_color(j), label=s, height=0.62, edgecolor="white", linewidth=1)
            left += sz[s].to_numpy()
        a.invert_yaxis()
        a.set_xscale("symlog", linthresh=10)
        a.set_xlabel("instances (COCO size: small < 32², medium < 96² px)")
        a.legend(loc="lower right")
        a.grid(axis="y", visible=False)

    def resolution(a):
        for s in splits:
            g = images[images.split == s]
            a.scatter(g.width, g.height, s=12, alpha=0.55, color=SPLIT_C[s], label=s, edgecolor="none")
        a.set(xlabel="width (px)", ylabel="height (px)")
        a.legend()

    def cooc(a):
        a.imshow(co.to_numpy(), cmap=SEQ_CMAP, vmin=0, vmax=1)
        a.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                v = co.iat[i, j]
                a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else INK)
        a.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
        a.set_yticks(range(len(names)), names, fontsize=7)

    panels = [Panel("instances", "Instances per class and split", instances, (6, h)),
              Panel("presence", "Images containing each class", presence, (6, h)),
              Panel("boxes_per_image", "Boxes per image", per_image, (6, h)),
              Panel("rel_area", "Box area / image area", dist("rel_area", "relative area (log)"), (6, h)),
              Panel("aspect", "Box aspect ratio (w / h)", lambda a: _aspect(a, bx, names), (6, h)),
              Panel("size_buckets", "COCO size buckets", sizes, (6, h)),
              Panel("resolution", "Image resolution", resolution, (6, h)),
              Panel("cooccurrence", "P(column | row) co-occurrence", cooc, (6.5, 6))]
    return emit(panels, out, "Detection dataset (cleaned)", show)


def _aspect(a, bx, names):
    data = [bx.loc[bx.name == n, "aspect"].to_numpy() for n in names]
    _boxplot(a, data, names)
    a.invert_yaxis()
    a.set_xscale("log")
    a.axvline(1, color=AXIS, ls="--", lw=1)
    a.set_xlabel("w / h (log)")
    a.grid(axis="y", visible=False)


def plot_center_heatmaps(boxes: pd.DataFrame, out: Path, show=False):
    def make(c):
        def draw(a):
            b = boxes[boxes.cls == c]
            H, _, _ = np.histogram2d(b.yc, b.xc, bins=20, range=[[0, 1], [0, 1]])
            a.imshow(H, cmap=SEQ_CMAP, extent=(0, 1, 1, 0), aspect="auto")
            a.grid(False)
            a.set_title(f"{CLASS_NAMES[c]} (n={len(b)})")
            a.set_xticks([0, 0.5, 1])
            a.set_yticks([0, 0.5, 1])
        return draw
    return emit([Panel(CLASS_NAMES[c], CLASS_NAMES[c], make(c), (3.4, 3.4)) for c in range(len(CLASS_NAMES))], out,
                "Where each part sits on the card (box centres, all splits)", show)


def plot_gt_samples(images: pd.DataFrame, boxes: pd.DataFrame, ids, out: Path, title: str, show=False, per_row: int = 3):
    from ..data.detection import load_rgb

    im = images.set_index("image_id")
    by = {k: g for k, g in boxes.groupby("image_id")}
    items = [(draw_boxes(load_rgb(im.at[i, "path"]), by.get(i, boxes.iloc[:0])), f"{i[:40]}") for i in ids]
    return _image_grid(items, out, title, per_row, show)


def plot_class_crops(images: pd.DataFrame, boxes: pd.DataFrame, out: Path, per_class: int = 4, seed: int = 0, show=False):
    """Examples of every part class (train split), one row per class."""
    from ..data.detection import load_rgb

    rng = np.random.default_rng(seed)
    paths = images.set_index("image_id").path
    items = []
    for c, name in enumerate(CLASS_NAMES):
        b = boxes[(boxes.cls == c) & (boxes.split == "train")]
        if b.empty:
            b = boxes[boxes.cls == c]
        pick = b.iloc[sorted(rng.choice(len(b), min(per_class, len(b)), replace=False))] if len(b) else b
        for r in pick.itertuples(index=False):
            img = load_rgb(paths[r.image_id])
            items.append((img.crop((int(r.x1), int(r.y1), int(np.ceil(r.x2)), int(np.ceil(r.y2)))), name))
        items += [(_blank(), "")] * (per_class - len(pick))
    return _image_grid(items, out, "Part classes — examples (train)", per_class, show)


def _blank():
    from PIL import Image

    return Image.new("RGB", (8, 8), (255, 255, 255))


# ------------------------------------------------------------------ per model
def plot_det_history(h: pd.DataFrame, out: Path, title: str, show=False):
    best = h.loc[h.is_best.astype(bool), "epoch"].max() if "is_best" in h and h.is_best.astype(bool).any() else None

    def lines(cols):
        def draw(a):
            for col, lab, c in cols:
                if col in h and h[col].notna().any():
                    a.plot(h.epoch, h[col], color=c, marker="o", markersize=2.5, lw=1.6, label=lab)
                    a.annotate(f"{h[col].dropna().iloc[-1]:.3g}", (h.epoch.iloc[-1], h[col].dropna().iloc[-1]),
                               xytext=(4, 0), textcoords="offset points", fontsize=7, color=c, va="center")
            if best is not None:
                a.axvline(best, color=AXIS, ls="--", lw=1)
            a.set_xlabel("epoch")
            a.legend()
        return draw

    comp = [c for c in h.columns if c.startswith("train_") and c not in ("train_loss",)][:4]
    panels = [Panel("loss", "Loss", lines([("train_loss", "train", TRAIN_C), ("val_loss", "val", VAL_C)])),
              Panel("map", "Validation mAP", lines([("val_map50", "mAP50", series_color(0)),
                                                    ("val_map", "mAP50:95", series_color(1))])),
              Panel("pr", "Validation precision / recall", lines([("val_precision", "precision", series_color(2)),
                                                                   ("val_recall", "recall", series_color(3))])),
              Panel("lr", "Learning rate", lines([("lr", "lr", series_color(6))])),
              Panel("epoch_time", "Epoch time (s)", lines([("epoch_time_s", "seconds", series_color(5))]))]
    if comp:
        panels.append(Panel("loss_terms", "Training loss terms",
                            lines([(c, c.replace("train_", ""), series_color(i)) for i, c in enumerate(comp)])))
    return emit(panels, out, f"{title}  (dashed = best epoch {best})", show)


def plot_per_class(pc_val: pd.DataFrame, pc_test: pd.DataFrame, out: Path, title: str, show=False):
    labels = _class_labels(pc_test)
    y = np.arange(len(labels))
    h = 0.42 * len(labels) + 1.3

    def grouped(col):
        def draw(a):
            for k, (pc, lab, c) in enumerate(((pc_val, "val", VAL_C), (pc_test, "test", TEST_C))):
                if col in pc:
                    v = pc[col].to_numpy(dtype=float)
                    a.barh(y + (k - 0.5) * 0.38, np.nan_to_num(v), height=0.36, color=c, label=lab)
                    for yi, vi in zip(y, v):
                        if np.isfinite(vi):
                            a.text(vi, yi + (k - 0.5) * 0.38, f" {vi:.2f}", va="center", fontsize=6.5, color=INK2)
            a.set_yticks(y, labels)
            a.invert_yaxis()
            a.set_xlim(0, 1.12)
            a.legend(loc="lower right")
            a.grid(axis="y", visible=False)
        return draw

    panels = [Panel("ap", "AP50:95 per class", grouped("ap"), (6, h)),
              Panel("ap50", "AP50 per class", grouped("ap50"), (6, h)),
              Panel("ap75", "AP75 per class", grouped("ap75"), (6, h))]
    if "f1" in pc_test:
        panels.append(Panel("f1", "F1 at the val-chosen confidence (IoU .5)", grouped("f1"), (6, h)))
    return emit(panels, out, title, show)


def plot_pr_curves(m: DM.Matches, out: Path, title: str, show=False):
    def per_class(c):
        def draw(a):
            for t, lab, col in ((0, "IoU .50", series_color(0)), (5, "IoU .75", series_color(1))):
                r, p = DM.pr_curve(m, c, t)
                a.plot(r, p, color=col, lw=1.8, label=lab)
            a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision")
            a.set_title(f"{CLASS_NAMES[c]} (n={int(m.ngt[:, c].sum())})")
            a.legend(loc="lower left")
        return draw

    def overlay(a):
        for c in range(m.n_cls):
            if m.ngt[:, c].sum():
                r, p = DM.pr_curve(m, c, 0)
                a.plot(r, p, color=CLASS_COLORS[c], lw=1.4, label=CLASS_NAMES[c])
        a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision")
        a.legend(fontsize=6.5, ncol=2, loc="lower left")

    panels = [Panel("all", "All classes (IoU .50)", overlay, (5.2, 4.2))]
    panels += [Panel(CLASS_NAMES[c], CLASS_NAMES[c], per_class(c), (4.2, 3.6)) for c in range(m.n_cls) if m.ngt[:, c].sum()]
    return emit(panels, out, title, show)


def plot_conf_curves(m_val: DM.Matches, thresholds: dict, out: Path, title: str, show=False):
    def make(idx, ylabel):
        def draw(a):
            for c in range(m_val.n_cls):
                if not m_val.ngt[:, c].sum():
                    continue
                g, *vals = DM.f1_curve(m_val, c)
                a.plot(g, vals[idx], color=CLASS_COLORS[c], lw=1.3, label=CLASS_NAMES[c])
                if idx == 2:
                    t = thresholds.get(c)
                    if t is not None:
                        a.scatter([t], [np.interp(t, g, vals[2])], color=CLASS_COLORS[c], s=22, zorder=3)
            a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="confidence threshold", ylabel=ylabel)
            a.legend(fontsize=6.5, ncol=2)
        return draw
    return emit([Panel("f1", "F1 vs confidence (dots = chosen)", make(2, "F1"), (5.6, 4.3)),
                 Panel("precision", "Precision vs confidence", make(0, "precision"), (5.6, 4.3)),
                 Panel("recall", "Recall vs confidence", make(1, "recall"), (5.6, 4.3))], out, title, show)


def plot_det_confusion(M: np.ndarray, out: Path, title: str, show=False):
    names = list(CLASS_NAMES) + ["background"]
    rown = M / np.maximum(M.sum(1, keepdims=True), 1)

    def draw(vals, fmt):
        def d(a):
            a.imshow(rown, cmap=SEQ_CMAP, vmin=0, vmax=1)
            a.grid(False)
            for i in range(len(names)):
                for j in range(len(names)):
                    v = vals[i, j]
                    if v:
                        a.text(j, i, fmt(v), ha="center", va="center", fontsize=6.5,
                               color="white" if rown[i, j] > 0.6 else INK)
            a.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
            a.set_yticks(range(len(names)), names, fontsize=7)
            a.set(xlabel="predicted", ylabel="true")
        return d
    return emit([Panel("counts", "Counts", draw(M, lambda v: str(int(v))), (6.8, 6.2)),
                 Panel("row_norm", "Row-normalised (recall per true class)", draw(rown, lambda v: f"{v:.2f}"), (6.8, 6.2))],
                out, title, show)


def plot_ap_by_size(pc: pd.DataFrame, out: Path, title: str, show=False):
    cols = [c for c in ("ap_small", "ap_medium", "ap_large") if c in pc]
    if not cols:
        return None
    labels = list(pc["class"])
    y = np.arange(len(labels))

    def draw(a):
        for k, col in enumerate(cols):
            v = pc[col].to_numpy(dtype=float)
            a.barh(y + (k - 1) * 0.27, np.nan_to_num(v), height=0.26, color=series_color(k),
                   label=f"{col[3:]} (n={int(pc[f'n_gt_{col[3:]}'].sum())})")
        a.set_yticks(y, labels)
        a.invert_yaxis()
        a.set_xlim(0, 1.05)
        a.set_xlabel("AP50:95")
        a.legend(loc="lower right")
        a.grid(axis="y", visible=False)
    return emit([Panel("ap_by_size", title, draw, (6.5, 0.45 * len(labels) + 1.4))], out, None, show)


def plot_pred_gallery(images: pd.DataFrame, gt: pd.DataFrame, pred: pd.DataFrame, ids, captions, out: Path, title: str,
                      show=False):
    """GT (left) and prediction at the operating point (right) for each image; 2 pairs per row."""
    from ..data.detection import load_rgb

    paths = images.set_index("image_id").path
    gtg = {k: g for k, g in gt.groupby("image_id")}
    prg = {k: g for k, g in pred.groupby("image_id")}
    items = []
    for i, cap in zip(ids, captions):
        im = load_rgb(paths[i])
        items.append((draw_boxes(im, gtg.get(i, gt.iloc[:0])), f"ground truth · {i[:26]}"))
        items.append((draw_boxes(im, prg.get(i, pred.iloc[:0]), show_score=True), f"prediction · {cap}"))
    return _image_grid(items, out, title, 4, show)


# ------------------------------------------------------------------ comparison
def plot_forest(df: pd.DataFrame, out: Path, title: str, show=False):
    """df: model, diff, lo, hi (paired bootstrap of test mAP difference vs the reference model)."""
    d = df.sort_values("diff")

    def draw(a):
        y = np.arange(len(d))
        a.errorbar(d["diff"], y, xerr=[d["diff"] - d["lo"], d["hi"] - d["diff"]], fmt="o", color=series_color(0),
                   ecolor=series_color(0), capsize=3)
        a.axvline(0, color=AXIS, ls="--", lw=1)
        a.set_yticks(y, d.model)
        for yi, r in zip(y, d.itertuples()):
            a.text(r.hi, yi, f"  {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", va="center", fontsize=7, color=INK2)
        a.set_xlabel("test mAP50:95 difference vs reference (95% CI)")
        a.grid(axis="y", visible=False)
    return emit([Panel("forest", title, draw, (7.5, 0.4 * len(d) + 1.5))], out, None, show)


def plot_det_inference(df: pd.DataFrame, out: Path, title: str, highlight: str | None = None, show=False):
    specs = [("gpu_fp16_e2e_median_ms", "GPU fp16 latency, 1 image (ms)"),
             ("gpu_fp32_e2e_median_ms", "GPU fp32 latency, 1 image (ms)"),
             ("gpu_fp16_bs16_imgs_s", "GPU fp16 throughput, batch 16 (img/s)"),
             ("gpu_fp16_e2e_p90_ms", "GPU fp16 p90 latency, 1 image (ms)"),
             ("gpu_fp16_mem_mb", "GPU memory, fp16 inference (MB)"),
             ("gpu_first_ms", "First (cold) GPU inference (ms)"),
             ("gpu_load_s", "Model load time, GPU (s)"),
             ("cpu1_e2e_median_ms", "CPU 1 thread latency (ms)"),
             ("cpu4_e2e_median_ms", "CPU 4 threads latency (ms)"),
             ("cpu1_e2e_p90_ms", "CPU 1 thread p90 latency (ms)"),
             ("cpu1_load_s", "Model load time, CPU (s)"),
             ("cpu1_rss_mb", "Process RAM after inference (MB)"),
             ("params_M", "Parameters (M)"), ("gflops", "GFLOPs per image"), ("size_mb", "Weights (MB)")]
    h = 0.34 * len(df) + 1.4
    panels = [Panel(c, t, _bars(df, c, highlight, "{:.3g}"), (4.4, h)) for c, t in specs
              if c in df and df[c].notna().any()]
    return emit(panels, out, title + (f"  (orange = {highlight})" if highlight else ""), show)


def _heat(table: pd.DataFrame, fmt: str = "{:.2f}", vmin=None, vmax=None, cmap=SEQ_CMAP):
    def draw(a):
        v = table.to_numpy(dtype=float)
        lo = np.nanmin(v) if vmin is None else vmin
        hi = np.nanmax(v) if vmax is None else vmax
        a.imshow(v, cmap=cmap, vmin=lo, vmax=hi if hi > lo else lo + 1e-9, aspect="auto")
        a.grid(False)
        mid = (lo + hi) / 2
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if np.isfinite(v[i, j]):
                    a.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=7.5,
                           color="white" if v[i, j] > mid + (hi - lo) * 0.2 else INK)
        a.set_xticks(range(v.shape[1]), table.columns, rotation=30, ha="right", fontsize=7.5)
        a.set_yticks(range(v.shape[0]), table.index, fontsize=7.5)
    return draw


def plot_class_heatmap(table: pd.DataFrame, out: Path, title: str, show=False):
    return emit([Panel("heatmap", title, _heat(table, "{:.2f}", 0, 1), (1.0 * table.shape[1] + 3, 0.42 * table.shape[0] + 1.8))],
                out, None, show)


# ------------------------------------------------------------------ OCR
def plot_ocr(summary: pd.DataFrame, by_class: pd.DataFrame, agree: pd.DataFrame, gold: pd.DataFrame | None, out: Path,
             title: str, show=False):
    s = summary.rename(columns={"engine": "model"})
    h = 0.4 * len(s) + 1.3
    panels = [Panel("time", "Median time per crop (ms)", _bars(s, "time_ms_median", None, "{:.0f}"), (4.4, h)),
              Panel("empty", "Empty output rate", _bars(s, "empty_rate", None, "{:.2f}"), (4.4, h)),
              Panel("conf", "Mean engine confidence", _bars(s, "conf_mean", None, "{:.2f}"), (4.4, h))]
    piv = lambda col: by_class.pivot(index="engine", columns="class", values=col)  # noqa: E731
    w = 0.9 * by_class["class"].nunique() + 3
    hh = 0.45 * by_class.engine.nunique() + 1.6
    panels += [Panel("empty_by_class", "Empty output rate by class", _heat(piv("empty_rate"), "{:.2f}", 0, 1), (w, hh)),
               Panel("bn_by_class", "Bengali character share by class", _heat(piv("bn_frac_mean"), "{:.2f}", 0, 1), (w, hh)),
               Panel("time_by_class", "Median ms per crop by class", _heat(piv("time_ms_median"), "{:.0f}"), (w, hh))]
    if agree is not None and len(agree) > 1:
        panels.append(Panel("agreement", "Agreement between engines (1 − norm. edit distance)",
                            _heat(agree, "{:.2f}", 0, 1), (0.9 * len(agree) + 3, 0.6 * len(agree) + 1.6)))
    if gold is not None and len(gold):
        cer_t = gold.pivot(index="engine", columns="class", values="cer")
        panels.append(Panel("cer", "CER on gold text (lower is better)", _heat(cer_t, "{:.2f}", 0, 1),
                            (0.9 * cer_t.shape[1] + 3, 0.45 * cer_t.shape[0] + 1.6)))
        wer_t = gold.pivot(index="engine", columns="class", values="wer")
        panels.append(Panel("wer", "WER on gold text (lower is better)", _heat(wer_t, "{:.2f}", 0, 1),
                            (0.9 * wer_t.shape[1] + 3, 0.45 * wer_t.shape[0] + 1.6)))
    return emit(panels, out, title, show)


def plot_parts_stats(parts: pd.DataFrame, out: Path, title: str, show=False):
    names = list(CLASS_NAMES)
    cnt = parts.groupby("name").size().reindex(names, fill_value=0)
    h = 0.38 * len(names) + 1.2

    def counts(a):
        a.barh(names, cnt, color=series_color(0), height=0.62)
        for i, v in enumerate(cnt):
            a.text(v, i, f" {int(v)}", va="center", fontsize=8, color=INK2)
        a.invert_yaxis()
        a.set_xlabel("extracted parts")
        a.grid(axis="y", visible=False)

    panels = [Panel("counts", "Extracted parts per class", counts, (6, h))]
    if "text" in parts:
        t = parts[parts.text.notna()].assign(n=lambda d: d.text.fillna("").str.len())
        cls_t = [n for n in names if (t.name == n).any()]

        def lengths(a):
            _boxplot(a, [t.loc[t.name == n, "n"].to_numpy() for n in cls_t], cls_t)
            a.invert_yaxis()
            a.set_xlabel("OCR characters per part")
            a.grid(axis="y", visible=False)
        if cls_t:
            panels.append(Panel("text_length", "OCR text length", lengths, (6, h)))
    sc = parts.groupby("name").score.median().reindex(names)

    def scores(a):
        a.barh(names, sc.fillna(0), color=series_color(2), height=0.62)
        a.invert_yaxis()
        a.set_xlim(0, 1.05)
        a.set_xlabel("median detection confidence")
        a.grid(axis="y", visible=False)
    panels.append(Panel("confidence", "Detection confidence of kept parts", scores, (6, h)))
    return emit(panels, out, title, show)
