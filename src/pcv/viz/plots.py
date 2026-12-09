"""Reusable figures: dataset overview, training history, evaluation, model comparison, inference.

Multi-panel statistics go through ``panels.emit`` -> saved as the full figure AND solo / groups of
2, 3, 4 panels (see viz/panels.py). Image grids (samples, errors, Grad-CAM) use large cells.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .panels import Panel, emit
from .style import (AXIS, CRITICAL, GOOD, GREY, INK, INK2, PLOT_LOCK, SEQ_CMAP, TEST_C, TRAIN_C, VAL_C, plt, save,
                    series_color)

CELL = 3.4  # inches per image cell in image grids (large, low density)


# ------------------------------------------------------------------ dataset
def plot_photocard_overview(index: pd.DataFrame, out: Path, show=False):
    """(v1 detection dataset) split × label, source × label, box classes, image sizes."""
    lab = {0: "real (is_fake=0)", 1: "fake (is_fake=1)"}

    def stacked(a, table, horizontal=False):
        left = np.zeros(len(table))
        for j, col in enumerate(table.columns):
            vals = table[col].to_numpy()
            if horizontal:
                a.barh(table.index.astype(str), vals, left=left, color=series_color(j), label=lab.get(col, col),
                       edgecolor="white", linewidth=2)
            else:
                a.bar(table.index.astype(str), vals, bottom=left, color=series_color(j), label=lab.get(col, col),
                      edgecolor="white", linewidth=2, width=0.6)
            left += vals
        for i, tot in enumerate(left):
            if horizontal:
                a.text(tot, i, f" {int(tot)}", va="center", color=INK2, fontsize=8)
            else:
                a.text(i, tot, f"{int(tot)}", ha="center", va="bottom", color=INK2, fontsize=8)
        a.legend()

    from ..data.photocards import box_table

    t = index.groupby(["split", "is_fake"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    t2 = index.groupby(["source", "is_fake"]).size().unstack(fill_value=0)
    vc = box_table(index).name.value_counts().sort_values()

    def boxes(a):
        a.barh(vc.index, vc.values, color=series_color(0), height=0.6)
        for i, v in enumerate(vc.values):
            a.text(v, i, f" {v}", va="center", color=INK2, fontsize=8)
        a.set_xlabel("boxes")

    def res(a):
        for j, (k, g) in enumerate(index.groupby("is_fake")):
            a.scatter(g.width, g.height, s=10, alpha=0.5, color=series_color(j), label=lab[k], edgecolor="none")
        a.set(xlabel="width (px)", ylabel="height (px)")
        a.legend()

    panels = [Panel("split", "Images per split", lambda a: stacked(a, t)),
              Panel("source", "Images per source", lambda a: stacked(a, t2.loc[t2.sum(1).sort_values().index], True)),
              Panel("boxes", "Annotated boxes per class", boxes)]
    if "width" in index:
        panels.append(Panel("resolution", "Image resolution", res))
    return emit(panels, out, "Detection dataset overview", show)


def plot_gate_composition(gdf: pd.DataFrame, out: Path, show=False):
    t = gdf.groupby(["split", "origin"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    order = sorted(t.columns, key=lambda c: (not c.startswith("photocard"), c))  # positives first
    t = t[order]

    def draw(ax):
        left = np.zeros(len(t))
        for j, col in enumerate(order):
            lbl = ("+ " if col.startswith("photocard") else "− ") + col
            ax.barh(t.index, t[col], left=left, color=series_color(j), label=lbl, edgecolor="white", linewidth=2,
                    height=0.6)
            for i, (l0, v) in enumerate(zip(left, t[col])):
                if v:
                    ax.text(l0 + v / 2, i, str(int(v)), ha="center", va="center", color="white", fontsize=8)
            left += t[col].to_numpy()
        for i, tot in enumerate(left):
            ax.text(tot, i, f"  {int(tot)}", va="center", color=INK2, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("samples")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=min(3, len(order)))

    return emit([Panel("composition", "Gate dataset composition (+ photocard / − not photocard)", draw, (9, 3.6))],
                out, None, show)


def _image_grid(items, out: Path, title: str, per_row: int = 4, show=False, title_color=INK2):
    """items: list of (PIL image, caption). Large cells, low density."""
    if not items:
        return None
    rows = int(np.ceil(len(items) / per_row))
    with PLOT_LOCK:
        fig, ax = plt.subplots(rows, per_row, figsize=(per_row * CELL, rows * (CELL + 0.35) + 0.5), squeeze=False)
        for k, a in enumerate(ax.ravel()):
            a.axis("off")
            if k < len(items):
                im, cap = items[k]
                a.imshow(im)
                a.set_title(cap, fontsize=9, color=title_color)
        fig.suptitle(title, fontweight="bold", fontsize=12)
        fig.tight_layout()
        return save(fig, out, show, pdf=False, photo=True)


def plot_sample_grid(dataset, groups: dict[str, list[int]], out: Path, title: str, show=False, per_row: int = 4):
    """One large grid per group (saved as <out>__<group>) + all groups together (<out>)."""
    out = Path(out)
    allitems = []
    for name, idxs in groups.items():
        items = [(dataset.load_pil(i), Path(dataset.df.path.iat[i]).name[:34]) for i in idxs]
        safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
        _image_grid(items, out.parent / f"{out.name}__{safe}", f"{title}: {name}", per_row)
        allitems += [(im, f"{name} · {cap[:22]}") for im, cap in items[:per_row]]
    return _image_grid(allitems, out, title, per_row, show)


# ------------------------------------------------------------------ training
def plot_history(h: pd.DataFrame, out: Path, title: str, show=False):
    best = h.loc[h.is_best, "epoch"].max() if h.is_best.any() else None
    frozen_to = h.loc[h.backbone_frozen, "epoch"].max() if "backbone_frozen" in h and h.backbone_frozen.any() else None
    specs = [
        ("loss", "Loss", [("train_loss", "train", TRAIN_C), ("val_loss", "val", VAL_C)], False),
        ("accuracy", "Accuracy", [("train_acc", "train", TRAIN_C), ("val_acc", "val", VAL_C)], False),
        ("val_f1_recall_spec", "Val F1 / recall / specificity",
         [("val_f1", "F1", series_color(0)), ("val_recall", "recall", series_color(1)),
          ("val_specificity", "specificity", series_color(2))], False),
        ("val_auc", "Val ROC-AUC / PR-AUC", [("val_roc_auc", "ROC-AUC", series_color(0)),
                                             ("val_pr_auc", "PR-AUC", series_color(1))], False),
        ("lr", "Learning rate", [("lr", "lr", series_color(0))], True),
        ("epoch_time", "Epoch time (s)", [("epoch_time_s", "epoch", series_color(0))], False),
    ]

    def make(cols, logy):
        def draw(a):
            for col, lbl, c in cols:
                if col in h:
                    a.plot(h.epoch, h[col], color=c, label=lbl, marker="o", markersize=3)
            if best is not None:
                a.axvline(best, color=AXIS, ls="--", lw=1)
            if frozen_to is not None:
                a.axvspan(0.5, frozen_to + 0.5, color="#f4f4f4", zorder=0)
            a.set_xlabel("epoch")
            if logy:
                a.set_yscale("log")
            if len(cols) > 1:
                a.legend()
        return draw

    panels = [Panel(k, t, make(cols, logy)) for k, t, cols, logy in specs]
    return emit(panels, out, f"{title} — training history (dashed = best epoch {best}, shaded = frozen backbone)", show)


# ------------------------------------------------------------------ evaluation
def plot_confusions(cms: dict[str, dict], out: Path, title: str, labels=("not photocard", "photocard"), show=False):
    def make(name, m):
        def draw(a):
            cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
            a.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
            a.grid(False)
            for i in range(2):
                for j in range(2):
                    a.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                           color="white" if norm[i, j] > 0.55 else INK, fontsize=10)
            a.set_xticks([0, 1], labels)
            a.set_yticks([0, 1], labels)
            a.set_xlabel("predicted")
            a.set_ylabel("true")
            a.set_title(f"{name} (thr={m['threshold']:.3f})")
        return draw

    return emit([Panel(n, n, make(n, m), (4.4, 3.9)) for n, m in cms.items()], out, title, show)


def plot_roc_pr(curves: dict[str, tuple], out: Path, title: str, show=False):
    """curves: name -> (y, p). Up to 8 series get categorical colors, rest grey."""
    def roc(a):
        for i, (name, (y, p)) in enumerate(curves.items()):
            try:
                fpr, tpr, _ = skm.roc_curve(y, p)
                a.plot(fpr, tpr, color=series_color(i), lw=1.8, label=f"{name} (AUC {skm.roc_auc_score(y, p):.4f})")
            except ValueError:
                pass
        a.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
        a.set(xlabel="false positive rate", ylabel="true positive rate")
        a.legend(loc="lower right")

    def pr(a):
        for i, (name, (y, p)) in enumerate(curves.items()):
            try:
                pr_, rc, _ = skm.precision_recall_curve(y, p)
                a.plot(rc, pr_, color=series_color(i), lw=1.8, label=f"{name} (AP {skm.average_precision_score(y, p):.4f})")
            except ValueError:
                pass
        a.set(xlabel="recall", ylabel="precision")
        a.legend(loc="lower left")

    return emit([Panel("roc", "ROC", roc, (5.4, 4.4)), Panel("pr", "Precision–Recall", pr, (5.4, 4.4))], out, title, show)


def plot_calibration_and_scores(y, p, threshold: float, out: Path, title: str, show=False, n_bins: int = 10,
                                labels=("not photocard", "photocard")):
    y, p = np.asarray(y), np.asarray(p)

    def rel(a):
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.any():
                xs.append(p[m].mean())
                ys.append(y[m].mean())
        a.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1, label="perfect")
        a.plot(xs, ys, color=series_color(0), marker="o", label="model")
        a.set(xlabel=f"mean predicted P({labels[1]})", ylabel=f"observed fraction {labels[1]}", xlim=(0, 1), ylim=(0, 1))
        a.legend()

    def hist(a):
        for j, (lbl, k) in enumerate([(labels[0], 0), (labels[1], 1)]):
            a.hist(p[y == k], bins=40, range=(0, 1), color=series_color(j), alpha=0.75, label=lbl)
        a.axvline(threshold, color=INK, ls="--", lw=1)
        a.set_yscale("log")
        a.text(threshold, a.get_ylim()[1] * 0.8, f" thr {threshold:.3f}", color=INK, fontsize=8, va="top")
        a.set(xlabel=f"P({labels[1]})", ylabel="count (log)")
        a.legend()

    return emit([Panel("reliability", "Reliability diagram", rel), Panel("scores", "Score distribution (test)", hist)],
                out, title, show)


def plot_error_gallery(dataset, idxs, probs, out: Path, title: str, show=False, per_row: int = 4, max_n: int = 12):
    idxs = list(idxs)[:max_n]
    items = []
    for k, i in enumerate(idxs):
        r = dataset.df.iloc[i]
        items.append((dataset.load_pil(i), f"{Path(r.path).name[:28]}\ntrue={r.origin}  p={probs[k]:.2f}"))
    return _image_grid(items, out, title, per_row, show, title_color=CRITICAL)


def plot_cam_grid(images, cams, titles, out: Path, title: str, show=False, per_row: int = 4):
    """Each sample = image (top) + Grad-CAM overlay (below). Large cells."""
    n = len(images)
    if not n:
        return None
    rows = int(np.ceil(n / per_row))
    with PLOT_LOCK:
        fig, ax = plt.subplots(rows * 2, per_row, figsize=(per_row * CELL * 0.9, rows * 2 * CELL * 0.9 + 0.5),
                               squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for k in range(n):
            r, c = divmod(k, per_row)
            ax[2 * r, c].imshow(images[k])
            ax[2 * r, c].set_title(titles[k], fontsize=9, color=INK2)
            ax[2 * r + 1, c].imshow(images[k])
            ax[2 * r + 1, c].imshow(cams[k], cmap="inferno", alpha=0.5,
                                    extent=(0, images[k].size[0], images[k].size[1], 0))
        fig.suptitle(title, fontweight="bold", fontsize=12)
        fig.tight_layout()
        return save(fig, out, show, pdf=False, photo=True)


# ------------------------------------------------------------------ comparison
def _bars(d: pd.DataFrame, m: str, highlight: str | None, fmt: str = "{:.4g}"):
    def draw(a):
        dd = d.dropna(subset=[m]).sort_values(m)
        colors = [series_color(1) if name == highlight else series_color(0) for name in dd.model]
        a.barh(dd.model, dd[m], color=colors, height=0.6)
        if len(dd):
            lo, hi = dd[m].min(), dd[m].max()
            span = hi - lo if hi > lo else max(abs(hi), 1e-3)
            a.set_xlim(max(0, lo - 0.6 * span) if lo >= 0 else lo - 0.6 * span, hi + 0.35 * span)
        for i, v in enumerate(dd[m]):
            a.text(v, i, " " + fmt.format(v), va="center", fontsize=8, color=INK2)
        a.grid(axis="y", visible=False)
    return draw


def plot_metric_bars(df: pd.DataFrame, metrics: list[str], out: Path, title: str, highlight: str | None = None,
                     show=False):
    """One panel per metric, models sorted, chosen model highlighted (orange)."""
    h = 0.34 * len(df) + 1.4
    panels = [Panel(m, m, _bars(df, m, highlight), (4.2, h)) for m in metrics if m in df]
    return emit(panels, out, title + (f"  (orange = {highlight})" if highlight else ""), show)


def plot_pareto(df: pd.DataFrame, x: str, y: str, out: Path, title: str, size: str | None = "params_M",
                highlight: str | None = None, logx: bool = True, show=False):
    """Accuracy–cost trade-off. One hue + direct labels (identity never by color)."""
    d0 = df.dropna(subset=[x, y])
    if d0.empty:
        return None

    def draw(ax):
        s = 30 + 200 * (d0[size] / d0[size].max()) if size and size in d0 and d0[size].max() > 0 else 50
        ax.scatter(d0[x], d0[y], s=s, color=series_color(0), alpha=0.75, edgecolor="white", linewidth=1.5, zorder=3)
        front, best = [], -np.inf
        for r in d0.sort_values(x).itertuples():
            if getattr(r, y) > best:
                front.append((getattr(r, x), getattr(r, y)))
                best = getattr(r, y)
        if len(front) > 1:
            fx, fy = zip(*front)
            ax.step(fx, fy, where="post", color=AXIS, lw=1.2, ls="--", zorder=2, label="Pareto front")
        for r in d0.itertuples():
            hl = r.model == highlight
            ax.annotate(r.model, (getattr(r, x), getattr(r, y)), xytext=(6, 4), textcoords="offset points",
                        fontsize=8, color=INK if hl else INK2, fontweight="bold" if hl else "normal")
            if hl:
                ax.scatter([getattr(r, x)], [getattr(r, y)], s=180, facecolor="none", edgecolor=series_color(1), lw=2.2,
                           zorder=4, label=f"chosen: {r.model}")
        if logx:
            ax.set_xscale("log")
        ax.set(xlabel=x, ylabel=y)
        if size and size in d0:
            ax.text(0.99, 0.02, f"marker area ∝ {size}", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06))

    return emit([Panel("pareto", title, draw, (7.5, 5))], out, None, show)


def plot_curve_overlay(histories: dict[str, pd.DataFrame], cols: list[str], out: Path, title: str, show=False):
    def make(col):
        def draw(a):
            for i, (name, h) in enumerate(histories.items()):
                if col in h:
                    a.plot(h.epoch, h[col], color=series_color(i), lw=1.6, label=name)
            a.set_xlabel("epoch")
            a.legend(fontsize=7)
        return draw
    return emit([Panel(c, c, make(c), (5.2, 4.0)) for c in cols], out, title, show)


def plot_group_heatmap(table: pd.DataFrame, out: Path, title: str, fmt: str = "{:.3f}", show=False):
    """Rows = models, cols = groups (e.g. class), values in [0,1]."""
    vals = table.to_numpy(dtype=float)

    def draw(ax):
        ax.imshow(vals, cmap=SEQ_CMAP, vmin=max(0, np.nanmin(vals) - 0.05), vmax=1, aspect="auto")
        ax.grid(False)
        vmid = (np.nanmin(vals) + 1) / 2
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                v = table.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                            color="white" if v > vmid + 0.25 else INK)
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=20, ha="right")
        ax.set_yticks(range(table.shape[0]), table.index)

    return emit([Panel("heatmap", title, draw, (1.6 * table.shape[1] + 3, 0.45 * table.shape[0] + 1.6))], out, None,
                show)


# ------------------------------------------------------------------ inference
def plot_inference(df: pd.DataFrame, out: Path, title: str, highlight: str | None = None, show=False):
    """CPU/GPU inference statistics + edge-device impact, one panel per statistic (only those measured)."""
    d = df.set_index("model")
    models = list(d.index)
    panels = []

    def lines(prefix_fmt, xs, xlabel, ylabel, logy=True):
        def draw(a):
            for i, m in enumerate(models):
                ys = [d.at[m, prefix_fmt.format(x)] if prefix_fmt.format(x) in d else np.nan for x in xs]
                if np.all(np.isnan(np.asarray(ys, dtype=float))):
                    continue
                a.plot(xs, ys, marker="o", color=series_color(i), lw=1.8 if m == highlight else 1.2,
                       label=m + (" ★" if m == highlight else ""))
            a.set(xlabel=xlabel, ylabel=ylabel)
            a.set_xticks(xs)
            if logy:
                a.set_yscale("log")
            a.legend(fontsize=7)
        return draw

    threads = sorted({int(c[3:].split("_")[0]) for c in d.columns if c.startswith("cpu") and c.endswith("_median_ms")
                      and c[3:].split("_")[0].isdigit()})
    if threads:
        panels.append(Panel("cpu_latency_threads", "CPU latency vs threads (batch 1, median)",
                            lines("cpu{}_median_ms", threads, "CPU threads", "ms / image (log)"), (5.4, 4.2)))
    bss = sorted({int(c.split("_bs")[1].split("_")[0]) for c in d.columns if c.startswith("gpu_fp16_bs") and c.endswith("_imgs_s")})
    if bss:
        panels.append(Panel("gpu_throughput", "GPU throughput vs batch (fp16)",
                            lines("gpu_fp16_bs{}_imgs_s", bss, "batch size", "images / s (log)"), (5.4, 4.2)))
        panels.append(Panel("gpu_latency", "GPU latency vs batch (fp16)",
                            lines("gpu_fp16_bs{}_ms", bss, "batch size", "ms / batch (log)"), (5.4, 4.2)))
    h = 0.34 * len(df) + 1.4
    for col, ttl in [("gpu_fp32_bs1_ms", "GPU latency, batch 1, fp32 (ms)"),
                     ("gpu_fp16_bs1_ms", "GPU latency, batch 1, fp16 (ms)"),
                     ("cpu1_p90_ms", "CPU 1-thread latency p90 (ms)"),
                     ("cpu_load_s", "Model load time on CPU (s)"),
                     ("cpu_first_infer_ms", "First (cold) inference on CPU (ms)"),
                     ("cpu_infer_rss_mb", "CPU memory for model + inference (MB)"),
                     ("onnx_cpu1_median_ms", "ONNX fp32, 1 thread (ms)"),
                     ("onnx_int8_cpu1_median_ms", "ONNX int8, 1 thread (ms)"),
                     ("onnx_int8_agreement", "ONNX int8 vs fp32 label agreement"),
                     ("impact_user_slowdown_same_core_1hz_pct", "User app slowdown, gate at 1 img/s, same core (%)"),
                     ("impact_user_slowdown_same_core_cont_pct", "User app slowdown, gate continuous, same core (%)"),
                     ("impact_user_slowdown_other_core_cont_pct", "User app slowdown, gate continuous, other core (%)"),
                     ("impact_user_jank_same_core_1hz_pct", "User app frames >16.7 ms, gate at 1 img/s (%)")]:
        if col in df and df[col].notna().any():
            panels.append(Panel(col, ttl, _bars(df, col, highlight), (4.6, h)))
    return emit(panels, out, title + (f"  (★/orange = {highlight})" if highlight else ""), show)


__all__ = [n for n in dir() if n.startswith("plot_")] + ["GOOD", "CRITICAL", "GREY", "TEST_C", "VAL_C"]
