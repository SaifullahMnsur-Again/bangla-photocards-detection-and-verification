"""House style for every figure in the paper (validated categorical palette, fixed order)."""
from __future__ import annotations

import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are saved, then shown inline as images via save(show=True)
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots — assign in this order, never cycle; >8 series fold to GREY.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "pcv_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
GOOD, CRITICAL = "#0aac23", "#dc3c3d"

# pyplot is not thread-safe; models train in parallel threads, so every figure is drawn under this lock
PLOT_LOCK = threading.RLock()

TRAIN_C, VAL_C, TEST_C = SERIES[0], SERIES[1], SERIES[2]


def series_color(i: int) -> str:
    return SERIES[i] if i < len(SERIES) else GREY


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "text.color": INK,
    })


def save(fig, path_stem: str | Path, show: bool = False, pdf: bool = True, photo: bool = False) -> Path:
    """Save PNG (+ vector PDF for the paper). Show inline if requested.
    photo=True (image grids: samples, galleries, Grad-CAM): JPEG q90 instead of PNG, no PDF (~10x smaller)."""
    p = Path(path_stem)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = p.with_suffix(".jpg" if photo else ".png")
    for old in ((".png", ".pdf") if photo else (".jpg",)):  # stale copy in the other format (e.g. from resume_from)
        p.with_suffix(old).unlink(missing_ok=True)
    if photo:
        fig.savefig(f, pil_kwargs={"quality": 90, "optimize": True})
    else:
        fig.savefig(f)
        if pdf:
            fig.savefig(p.with_suffix(".pdf"))
    if show:
        try:
            from IPython.display import Image, display

            display(Image(filename=str(f)))
        except Exception:
            pass
    plt.close(fig)
    return f


def figure_file(stem: str | Path) -> Path | None:
    """The saved raster of a figure stem (.png chart or .jpg photo grid), or None."""
    p = Path(stem)
    for ext in (".png", ".jpg"):
        if p.with_suffix(ext).exists():
            return p.with_suffix(ext)
    return None


apply_style()
