"""Live training chart for notebooks: one figure per model, redrawn in place after each epoch.

Uses an IPython display handle (``display_id``) so it updates without clearing the cell's other
output (progress bars, log lines). Outside a notebook it does nothing.
"""
from __future__ import annotations

import io

import pandas as pd

from .style import AXIS, PLOT_LOCK, TRAIN_C, VAL_C, plt, series_color


class LiveCurves:
    def __init__(self, title: str, enabled: bool = True):
        self.title = title
        self.handle = None
        self.enabled = enabled
        if enabled:
            try:
                from IPython import get_ipython
                from IPython.display import display

                if get_ipython() is None:
                    self.enabled = False
                else:
                    self.handle = display({"text/plain": f"[live] {title}: waiting for epoch 1"}, raw=True,
                                          display_id=True)
            except ImportError:
                self.enabled = False

    def __call__(self, h: pd.DataFrame) -> None:
        if not self.enabled or self.handle is None or h.empty:
            return
        with PLOT_LOCK:
            self._draw(h)

    def _draw(self, h: pd.DataFrame) -> None:
        from IPython.display import Image

        fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
        ax[0].plot(h.epoch, h.train_loss, color=TRAIN_C, marker="o", markersize=3, label="train")
        ax[0].plot(h.epoch, h.val_loss, color=VAL_C, marker="o", markersize=3, label="val")
        ax[0].set_title("loss")
        ax[1].plot(h.epoch, h.train_acc, color=TRAIN_C, marker="o", markersize=3, label="train")
        ax[1].plot(h.epoch, h.val_acc, color=VAL_C, marker="o", markersize=3, label="val")
        ax[1].set_title("accuracy")
        ax[2].plot(h.epoch, h.val_roc_auc, color=series_color(0), marker="o", markersize=3, label="val ROC-AUC")
        ax[2].plot(h.epoch, h.val_f1, color=series_color(1), marker="o", markersize=3, label="val F1")
        ax[2].set_title("validation")
        best = h.loc[h.is_best, "epoch"].max() if h.is_best.any() else None
        for a in ax:
            a.set_xlabel("epoch")
            a.legend()
            if best is not None:
                a.axvline(best, color=AXIS, ls="--", lw=1)
        last = h.iloc[-1]
        fig.suptitle(f"{self.title} — epoch {int(last.epoch)} | val loss {last.val_loss:.4f} "
                     f"acc {last.val_acc:.3f} AUC {last.val_roc_auc:.4f} (dashed = best {best})",
                     fontweight="bold", fontsize=9)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        self.handle.update(Image(data=buf.getvalue()))


class LiveMulti:
    """One live chart for several models training at once (e.g. one per GPU): chosen history columns
    for every model, redrawn in place whenever ``update`` is called with new histories."""

    def __init__(self, title: str, cols: list[tuple[str, str]], enabled: bool = True):
        self.title, self.cols = title, cols
        self.handle = None
        self.enabled = enabled
        if enabled:
            try:
                from IPython import get_ipython
                from IPython.display import display

                if get_ipython() is None:
                    self.enabled = False
                else:
                    self.handle = display({"text/plain": f"[live] {title}: waiting for the first epoch"}, raw=True,
                                          display_id=True)
            except ImportError:
                self.enabled = False

    def update(self, histories: dict[str, pd.DataFrame]) -> None:
        hs = {k: h for k, h in histories.items() if h is not None and len(h)}
        if not self.enabled or self.handle is None or not hs:
            return
        from IPython.display import Image

        with PLOT_LOCK:
            fig, ax = plt.subplots(1, len(self.cols), figsize=(4.2 * len(self.cols), 3.0), squeeze=False)
            for a, (col, label) in zip(ax[0], self.cols):
                for i, (name, h) in enumerate(hs.items()):
                    if col in h and h[col].notna().any():
                        a.plot(h.epoch, h[col], color=series_color(i), lw=1.5, marker="o", markersize=2, label=name)
                a.set_title(label)
                a.set_xlabel("epoch")
                a.legend(fontsize=7)
            fig.suptitle(self.title, fontweight="bold", fontsize=9)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80)
            plt.close(fig)
        self.handle.update(Image(data=buf.getvalue()))
