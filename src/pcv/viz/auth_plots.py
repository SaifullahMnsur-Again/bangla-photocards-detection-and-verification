"""Phase 3 figures (real vs fake photocard). House style from pcv.viz.style; statistics via panels.emit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .panels import Panel, emit
from .plots import _image_grid
from .style import AXIS, INK2, series_color

LABELS = ("real", "fake")


def plot_auth_dataset(images: pd.DataFrame, out: Path, show=False):
    """Images per split and label; image size and aspect ratio by label."""
    ct = images.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])

    def counts(a):
        x = np.arange(len(ct))
        for j, lab in enumerate((0, 1)):
            v = ct.get(lab, pd.Series(0, index=ct.index)).to_numpy()
            a.bar(x + (j - 0.5) * 0.38, v, 0.38, color=series_color(j), label=LABELS[j])
            for xi, vi in zip(x, v):
                a.text(xi + (j - 0.5) * 0.38, vi, f"{vi}", ha="center", va="bottom", fontsize=8, color=INK2)
        a.set_xticks(x, ct.index)
        a.set_ylabel("images")
        a.legend()

    def sizes(a):
        for j, lab in enumerate((0, 1)):
            d = images[images.label == lab]
            a.scatter(d.width, d.height, s=10, alpha=0.5, color=series_color(j), label=LABELS[j])
        a.set(xlabel="width (px)", ylabel="height (px)")
        a.legend()

    def aspect(a):
        for j, lab in enumerate((0, 1)):
            d = images[images.label == lab]
            a.hist(d.width / d.height, bins=40, range=(0.4, 2.2), alpha=0.7, color=series_color(j), label=LABELS[j])
        a.set(xlabel="aspect ratio (w / h)", ylabel="images")
        a.legend()

    return emit([Panel("counts", "Images per split and label", counts), Panel("sizes", "Image size", sizes),
                 Panel("aspect", "Aspect ratio", aspect)], out, "Authenticity dataset", show)


def plot_samples(images: pd.DataFrame, idxs: list[int], out: Path, title: str, show=False, per_row: int = 4):
    from ..data.detection import load_rgb

    items = [(load_rgb(images.path.iat[i], max_side=640), f"{LABELS[images.label.iat[i]]} · {images.split.iat[i]}")
             for i in idxs]
    return _image_grid(items, out, title, per_row, show)


def plot_view_examples(views: dict[str, np.ndarray], idxs: list[int], labels, out: Path, show=False):
    """Rows = images, columns = what each model sees (full, branding-masked, one native patch, part crops)."""
    from PIL import Image

    items = []
    for i in idxs:
        for name, arr in views.items():
            a = arr[i]
            if a.ndim == 4:  # patches / crops: show the first non-empty one
                k = next((j for j in range(len(a)) if a[j].any()), 0)
                a = a[k]
                cap = f"{name}[{k}]"
            else:
                cap = name
            items.append((Image.fromarray(a), f"{LABELS[int(labels[i])]} · {cap}"))
    return _image_grid(items, out, "Model inputs per view (grey = branding masked)", len(views), show)


def plot_feature_auc(df: pd.DataFrame, out: Path, title: str, show=False, top: int = 20):
    """df: feature, auc (train split, univariate). Bars = |AUC − 0.5| separability, label = direction."""
    d = df.assign(sep=(df.auc - 0.5).abs()).sort_values("sep", ascending=False).head(top).iloc[::-1]

    def draw(a):
        cols = [series_color(1) if v > 0.5 else series_color(0) for v in d.auc]
        a.barh(d.feature, d.auc - 0.5, color=cols)
        a.axvline(0, color=AXIS, lw=1)
        for k, v in enumerate(d.auc):
            a.text(v - 0.5, k, f" {v:.2f} ", va="center", ha="left" if v > 0.5 else "right", fontsize=7, color=INK2)
        a.set_xlabel("univariate ROC-AUC − 0.5  (orange: higher in fake, blue: higher in real)")
        a.set_xlim(-0.55, 0.55)
        a.grid(axis="y", visible=False)

    return emit([Panel("feature_auc", title, draw, (7.5, 0.28 * len(d) + 1.4))], out, None, show)


def plot_importance(df: pd.DataFrame, out: Path, title: str, show=False, top: int = 20):
    """df: feature, mean, std (permutation importance)."""
    d = df.sort_values("mean", ascending=False).head(top).iloc[::-1]

    def draw(a):
        a.barh(d.feature, d["mean"], xerr=d["std"], color=series_color(0), error_kw={"ecolor": AXIS, "lw": 1})
        a.set_xlabel("drop in validation log-likelihood when the feature is shuffled")
        a.grid(axis="y", visible=False)

    return emit([Panel("importance", title, draw, (7.5, 0.28 * len(d) + 1.4))], out, None, show)


def plot_loso(acc: pd.DataFrame, pooled: pd.DataFrame, out: Path, show=False):
    """acc: models × held-out outlet (accuracy on that unseen outlet); pooled: model, pooled_auc, pooled_bal_acc,
    given_test_auc."""
    vals = acc.to_numpy(float)

    def heat(a):
        from .style import SEQ_CMAP

        a.imshow(vals, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
        a.grid(False)
        for i in range(acc.shape[0]):
            for j in range(acc.shape[1]):
                v = vals[i, j]
                if v == v:
                    a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "#191919")
        a.set_xticks(range(acc.shape[1]), acc.columns, rotation=20, ha="right")
        a.set_yticks(range(acc.shape[0]), acc.index)

    def bars(a):
        d = pooled.set_index("model")
        cols = [c for c in ("given_test_auc", "pooled_auc", "pooled_bal_acc") if c in d]
        y = np.arange(len(d))
        h = 0.8 / max(len(cols), 1)
        for j, c in enumerate(cols):
            a.barh(y + (j - (len(cols) - 1) / 2) * h, d[c], h, color=series_color(j), label=c)
        a.axvline(0.5, color=AXIS, ls="--", lw=1)
        a.set_yticks(y, d.index)
        a.set_xlim(0, 1.05)
        a.legend(loc="lower right", fontsize=7)
        a.grid(axis="y", visible=False)

    return emit([Panel("per_outlet", "Accuracy on the held-out (unseen) outlet", heat,
                       (1.5 * acc.shape[1] + 3, 0.5 * acc.shape[0] + 1.8)),
                 Panel("pooled", "Given split vs leave-one-outlet-out", bars, (6.0, 0.5 * len(pooled) + 1.8))],
                out, "Leave-one-outlet-out generalisation", show)


def plot_branding_attention(df: pd.DataFrame, out: Path, show=False):
    """df: model, cam_branding_mass, branding_area. Where the Grad-CAM mass falls vs the branding area."""
    d = df.sort_values("cam_branding_mass")

    def draw(a):
        y = np.arange(len(d))
        a.barh(y + 0.2, d.cam_branding_mass, 0.4, color=series_color(1), label="Grad-CAM mass on branding")
        a.barh(y - 0.2, d.branding_area, 0.4, color=series_color(0), label="branding share of the image area")
        a.set_yticks(y, d.model)
        a.set_xlim(0, 1)
        a.legend(loc="lower right", fontsize=7)
        a.grid(axis="y", visible=False)

    return emit([Panel("branding_attention", "Does the model look at the outlet's name and logo?", draw,
                       (7.0, 0.5 * len(d) + 1.8))], out, None, show)
