"""Reusable figures: dataset overview, training history, evaluation, model comparison."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .style import (AXIS, CRITICAL, GOOD, GREY, INK, INK2, SEQ_CMAP, TEST_C, TRAIN_C, VAL_C, plt, save,
                    series_color)


# ------------------------------------------------------------------ dataset
def plot_photocard_overview(index: pd.DataFrame, out: Path, show=False):
    """Split × label, source × label, box classes, image sizes."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    lab = {0: "real (is_fake=0)", 1: "fake (is_fake=1)"}

    def stacked(a, table, title, horizontal=False):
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
        a.set_title(title)
        a.legend()

    t = index.groupby(["split", "is_fake"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    stacked(ax[0, 0], t, "Images per split")
    ax[0, 0].set_ylabel("images")
    t2 = index.groupby(["source", "is_fake"]).size().unstack(fill_value=0)
    stacked(ax[0, 1], t2.loc[t2.sum(1).sort_values().index], "Images per source (label is source-determined)", horizontal=True)
    from ..data.photocards import box_table

    bt = box_table(index)
    vc = bt.name.value_counts().sort_values()
    ax[1, 0].barh(vc.index, vc.values, color=series_color(0), height=0.6)
    for i, v in enumerate(vc.values):
        ax[1, 0].text(v, i, f" {v}", va="center", color=INK2, fontsize=8)
    ax[1, 0].set_title("Annotated boxes per class")
    ax[1, 0].set_xlabel("boxes")
    if "width" in index:
        for j, (k, g) in enumerate(index.groupby("is_fake")):
            ax[1, 1].scatter(g.width, g.height, s=10, alpha=0.5, color=series_color(j), label=lab[k], edgecolor="none")
        ax[1, 1].set_xlabel("width (px)")
        ax[1, 1].set_ylabel("height (px)")
        ax[1, 1].set_title("Image resolution")
        ax[1, 1].legend()
    fig.tight_layout()
    return save(fig, out, show)


def plot_gate_composition(gdf: pd.DataFrame, out: Path, show=False):
    t = gdf.groupby(["split", "origin"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    order = sorted(t.columns, key=lambda c: (not c.startswith("photocard"), c))  # positives first
    t = t[order]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    left = np.zeros(len(t))
    for j, col in enumerate(order):
        lbl = ("+ " if col.startswith("photocard") else "− ") + col
        ax.barh(t.index, t[col], left=left, color=series_color(j), label=lbl, edgecolor="white", linewidth=2, height=0.6)
        left += t[col].to_numpy()
    for i, tot in enumerate(left):
        ax.text(tot, i, f"  {int(tot)}", va="center", color=INK2, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("samples")
    ax.set_title("Gate dataset composition (+ photocard / − not photocard)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=min(3, len(order)))
    fig.tight_layout()
    return save(fig, out, show)


def plot_sample_grid(dataset, groups: dict[str, list[int]], out: Path, title: str, show=False, per_row: int = 6):
    """groups: row label -> list of dataset indices (dataset.load_pil(i) must exist)."""
    rows = len(groups)
    fig, ax = plt.subplots(rows, per_row, figsize=(per_row * 1.9, rows * 2.1))
    ax = np.atleast_2d(ax)
    for r, (name, idxs) in enumerate(groups.items()):
        for c in range(per_row):
            a = ax[r, c]
            a.axis("off")
            if c < len(idxs):
                a.imshow(dataset.load_pil(idxs[c]))
            if c == 0:
                a.set_title(name, loc="left", fontsize=8, color=INK2)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show, pdf=False)


# ------------------------------------------------------------------ training
def plot_history(h: pd.DataFrame, out: Path, title: str, show=False):
    best = h.loc[h.is_best, "epoch"].max() if h.is_best.any() else None
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    panels = [
        ("Loss", [("train_loss", "train", TRAIN_C), ("val_loss", "val", VAL_C)]),
        ("Accuracy", [("train_acc", "train", TRAIN_C), ("val_acc", "val", VAL_C)]),
        ("Val F1 / recall / specificity", [("val_f1", "F1", series_color(0)), ("val_recall", "recall", series_color(1)),
                                           ("val_specificity", "specificity", series_color(2))]),
        ("Val ROC-AUC / PR-AUC", [("val_roc_auc", "ROC-AUC", series_color(0)), ("val_pr_auc", "PR-AUC", series_color(1))]),
        ("Learning rate", [("lr", "lr", series_color(0))]),
        ("Epoch time (s)", [("epoch_time_s", "epoch", series_color(0))]),
    ]
    for a, (name, cols) in zip(ax.ravel(), panels):
        for col, lbl, c in cols:
            if col in h:
                a.plot(h.epoch, h[col], color=c, label=lbl, marker="o", markersize=3)
        if best is not None:
            a.axvline(best, color=AXIS, ls="--", lw=1)
        if "frozen" not in name and h.get("backbone_frozen", pd.Series(dtype=bool)).any():
            a.axvspan(0.5, h.loc[h.backbone_frozen, "epoch"].max() + 0.5, color="#f4f4f4", zorder=0)
        a.set_title(name)
        a.set_xlabel("epoch")
        if len(cols) > 1:
            a.legend()
    ax[1, 1].set_yscale("log")
    fig.suptitle(f"{title} — training history (dashed = best epoch {best}, shaded = frozen backbone)",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


# ------------------------------------------------------------------ evaluation
def plot_confusions(cms: dict[str, dict], out: Path, title: str, labels=("not photocard", "photocard"), show=False):
    fig, ax = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 3.6))
    ax = np.atleast_1d(ax)
    for a, (name, m) in zip(ax, cms.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        a.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        a.grid(False)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                       color="white" if norm[i, j] > 0.55 else INK, fontsize=9)
        a.set_xticks([0, 1], labels)
        a.set_yticks([0, 1], labels)
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.set_title(f"{name} (thr={m['threshold']:.3f})")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


def plot_roc_pr(curves: dict[str, tuple], out: Path, title: str, show=False):
    """curves: name -> (y, p). Up to 8 series get categorical colors, rest grey."""
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, (name, (y, p)) in enumerate(curves.items()):
        c = series_color(i)
        try:
            fpr, tpr, _ = skm.roc_curve(y, p)
            ax[0].plot(fpr, tpr, color=c, lw=1.8, label=f"{name} (AUC {skm.roc_auc_score(y, p):.4f})")
            pr, rc, _ = skm.precision_recall_curve(y, p)
            ax[1].plot(rc, pr, color=c, lw=1.8, label=f"{name} (AP {skm.average_precision_score(y, p):.4f})")
        except ValueError:
            continue
    ax[0].plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision–Recall")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "lower left")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


def plot_calibration_and_scores(y, p, threshold: float, out: Path, title: str, show=False, n_bins: int = 10):
    y, p = np.asarray(y), np.asarray(p)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(p[m].mean())
            ys.append(y[m].mean())
            ns.append(m.sum())
    ax[0].plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1, label="perfect")
    ax[0].plot(xs, ys, color=series_color(0), marker="o", label="model")
    ax[0].set(xlabel="mean predicted P(photocard)", ylabel="observed fraction photocard", title="Reliability diagram",
              xlim=(0, 1), ylim=(0, 1))
    ax[0].legend()
    for j, (lbl, k) in enumerate([("not photocard", 0), ("photocard", 1)]):
        ax[1].hist(p[y == k], bins=40, range=(0, 1), color=series_color(j), alpha=0.75, label=lbl)
    ax[1].axvline(threshold, color=INK, ls="--", lw=1)
    ax[1].text(threshold, ax[1].get_ylim()[1] * 0.95, f" thr {threshold:.3f}", color=INK, fontsize=8, va="top")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="P(photocard)", ylabel="count (log)", title="Score distribution (test)")
    ax[1].legend()
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


def plot_error_gallery(dataset, idxs, probs, out: Path, title: str, show=False, per_row: int = 6, max_n: int = 18):
    idxs = list(idxs)[:max_n]
    if not idxs:
        return None
    rows = int(np.ceil(len(idxs) / per_row))
    fig, ax = plt.subplots(rows, per_row, figsize=(per_row * 1.9, rows * 2.2))
    ax = np.atleast_2d(ax)
    for k, a in enumerate(ax.ravel()):
        a.axis("off")
        if k < len(idxs):
            i = idxs[k]
            r = dataset.df.iloc[i]
            a.imshow(dataset.load_pil(i))
            a.set_title(f"{r.origin[:18]}\ny={r.label} p={probs[k]:.2f}", fontsize=7, color=CRITICAL)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show, pdf=False)


# ------------------------------------------------------------------ comparison
def plot_metric_bars(df: pd.DataFrame, metrics: list[str], out: Path, title: str, highlight: str | None = None,
                     show=False):
    """One small panel per metric, models sorted, chosen model highlighted."""
    n = len(metrics)
    fig, ax = plt.subplots(1, n, figsize=(3.4 * n, 0.32 * len(df) + 1.4), sharey=False)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, metrics):
        d = df.sort_values(m)
        colors = [series_color(1) if name == highlight else series_color(0) for name in d.model]
        a.barh(d.model, d[m], color=colors, height=0.6)
        lo = d[m].min()
        hi = d[m].max()
        span = hi - lo if hi > lo else max(abs(hi), 1e-3)
        a.set_xlim(max(0, lo - 0.6 * span) if lo >= 0 else lo - 0.6 * span, hi + 0.35 * span)
        for i, v in enumerate(d[m]):
            a.text(v, i, f" {v:.4g}", va="center", fontsize=7, color=INK2)
        a.set_title(m)
        a.grid(axis="y", visible=False)
    fig.suptitle(title + (f"  (orange = {highlight})" if highlight else ""), fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


def plot_pareto(df: pd.DataFrame, x: str, y: str, out: Path, title: str, size: str | None = "params_M",
                highlight: str | None = None, logx: bool = True, show=False):
    """Accuracy–cost trade-off. One hue + direct labels (identity never by color)."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    s = 30 + 200 * (df[size] / df[size].max()) if size and size in df else 50
    ax.scatter(df[x], df[y], s=s, color=series_color(0), alpha=0.75, edgecolor="white", linewidth=1.5, zorder=3)
    # Pareto front (min x, max y)
    d = df.sort_values(x)
    front, best = [], -np.inf
    for r in d.itertuples():
        if getattr(r, y) > best:
            front.append((getattr(r, x), getattr(r, y)))
            best = getattr(r, y)
    if len(front) > 1:
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color=AXIS, lw=1.2, ls="--", zorder=2, label="Pareto front")
    for r in df.itertuples():
        hl = r.model == highlight
        ax.annotate(r.model, (getattr(r, x), getattr(r, y)), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=INK if hl else INK2, fontweight="bold" if hl else "normal")
        if hl:
            ax.scatter([getattr(r, x)], [getattr(r, y)], s=180, facecolor="none", edgecolor=series_color(1), lw=2.2,
                       zorder=4, label=f"chosen: {r.model}")
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=x, ylabel=y, title=title)
    if size and size in df:
        ax.text(0.99, 0.02, f"marker area ∝ {size}", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06))
    fig.tight_layout()
    return save(fig, out, show)


def plot_curve_overlay(histories: dict[str, pd.DataFrame], cols: list[str], out: Path, title: str, show=False):
    fig, ax = plt.subplots(1, len(cols), figsize=(5 * len(cols), 3.8))
    ax = np.atleast_1d(ax)
    for a, col in zip(ax, cols):
        for i, (name, h) in enumerate(histories.items()):
            if col in h:
                a.plot(h.epoch, h[col], color=series_color(i), lw=1.6, label=name)
        a.set(title=col, xlabel="epoch")
    ax[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show)


def plot_group_heatmap(table: pd.DataFrame, out: Path, title: str, fmt: str = "{:.3f}", show=False):
    """Rows = models, cols = groups (e.g. origin), values in [0,1]."""
    fig, ax = plt.subplots(figsize=(1.4 * table.shape[1] + 3, 0.42 * table.shape[0] + 1.6))
    ax.imshow(table.to_numpy(dtype=float), cmap=SEQ_CMAP, vmin=max(0, np.nanmin(table.to_numpy(dtype=float)) - 0.05),
              vmax=1, aspect="auto")
    ax.grid(False)
    vmid = (np.nanmin(table.to_numpy(dtype=float)) + 1) / 2
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if v > vmid + 0.25 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=25, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_title(title)
    fig.tight_layout()
    return save(fig, out, show)


def plot_cam_grid(images, cams, titles, out: Path, title: str, show=False, per_row: int = 6):
    n = len(images)
    if not n:
        return None
    rows = int(np.ceil(n / per_row))
    fig, ax = plt.subplots(rows * 2, per_row, figsize=(per_row * 1.9, rows * 4.0))
    ax = np.atleast_2d(ax)
    for a in ax.ravel():
        a.axis("off")
    for k in range(n):
        r, c = divmod(k, per_row)
        ax[2 * r, c].imshow(images[k])
        ax[2 * r, c].set_title(titles[k], fontsize=7, color=INK2)
        ax[2 * r + 1, c].imshow(images[k])
        ax[2 * r + 1, c].imshow(cams[k], cmap="inferno", alpha=0.5, extent=(0, images[k].size[0], images[k].size[1], 0))
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return save(fig, out, show, pdf=False)


__all__ = [n for n in dir() if n.startswith("plot_")] + ["GOOD", "CRITICAL", "GREY", "TEST_C"]
