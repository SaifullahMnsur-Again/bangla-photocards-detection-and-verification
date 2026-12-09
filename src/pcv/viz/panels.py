"""Panel-based figure rendering: every multi-panel figure is also saved solo and in groups.

A figure is a list of ``Panel`` (each draws onto one Axes). ``emit`` saves:

    <out>.png/.pdf                       all panels (the overview figure)
    panels/<out>__<key>.png/.pdf         each panel alone           (group size 1)
    panels/<out>__g2_<j>.png/.pdf        consecutive pairs, 1×2     (group size 2)
    panels/<out>__g3_<j>.png/.pdf        consecutive triples, 1×3   (group size 3)
    panels/<out>__g4_<j>.png/.pdf        consecutive quads, 2×2     (group size 4)

so the same statistic can go into a paper column (solo), a two-column row (pairs), a slide (3/4),
or an appendix (all). Group sizes and PDF output are configurable via ``configure``.
With ``show_panels`` (default on), a figure shown in the notebook is followed by each of its panels
rendered on its own, so every statistic can be read individually as well as side by side.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .style import PLOT_LOCK, plt, save

SETTINGS = {"groups": [1, 2, 3, 4], "pdf": True, "show_panels": True}


def configure(groups=None, pdf=None, show_panels=None) -> None:
    if show_panels is not None:
        SETTINGS["show_panels"] = bool(show_panels)
    if groups is not None:
        SETTINGS["groups"] = sorted({int(g) for g in groups if 1 <= int(g) <= 4})
    if pdf is not None:
        SETTINGS["pdf"] = bool(pdf)


@dataclass
class Panel:
    key: str                          # file-safe id, e.g. "loss"
    title: str                        # axes title
    draw: Callable                    # draw(ax) -> None
    size: tuple = (5.0, 3.8)          # inches per panel


def _grid(n: int) -> tuple[int, int]:
    if n <= 3:
        return 1, n
    if n == 4:
        return 2, 2
    return math.ceil(n / 3), 3


def _figure(panels: list[Panel], suptitle: str | None):
    r, c = _grid(len(panels))
    w = max(p.size[0] for p in panels)
    h = max(p.size[1] for p in panels)
    fig, axes = plt.subplots(r, c, figsize=(c * w, r * h + (0.45 if suptitle else 0)), squeeze=False)
    flat = axes.ravel()
    for a, p in zip(flat, panels):
        p.draw(a)
        if not a.get_title():
            a.set_title(p.title)
    for a in flat[len(panels):]:
        a.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontweight="bold")
    fig.tight_layout()
    return fig


def emit(panels: list[Panel], out: Path, title: str | None = None, show: bool = False) -> Path | None:
    """Render the overview figure + solo/group variants (see module doc). Thread-safe."""
    panels = [p for p in panels if p is not None]
    if not panels:
        return None
    out = Path(out)
    pdf = SETTINGS["pdf"]
    with PLOT_LOCK:
        main = save(_figure(panels, title), out, show, pdf=pdf)
        n = len(panels)
        if n == 1:
            return main
        pdir = out.parent / "panels"
        solo = 1 in SETTINGS["groups"] or (show and SETTINGS["show_panels"])
        if solo:
            for p in panels:
                save(_figure([p], f"{title} — {p.title}" if title else None), pdir / f"{out.name}__{p.key}",
                     show and SETTINGS["show_panels"], pdf=pdf)
        for k in SETTINGS["groups"]:
            if 1 < k < n:
                for j, i in enumerate(range(0, n, k), 1):
                    chunk = panels[i:i + k]
                    if len(chunk) < 2:
                        continue  # a 1-panel leftover is already saved solo
                    save(_figure(chunk, title), pdir / f"{out.name}__g{k}_{j}", pdf=pdf)
    return main
