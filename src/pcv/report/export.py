"""Bundle a phase's results into zip files and show download links (Kaggle interactive sessions).

    <phase>_results.zip  research/<phase>/** + outputs/<phase>/** without weights
                         (histories, metrics, predictions, logs, figures, tables) — small
    <phase>_models.zip   outputs/<phase>/** weights only (*.pt, *.onnx) — large

Committed (Save & Run All) runs don't need this: everything in /kaggle/working is on the
version's Output tab. These zips are for interactive sessions and one-click downloads.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

from ..paths import OUTPUT_DIR, RESEARCH_DIR, WORKING_DIR, ensure

WEIGHT_EXTS = {".pt", ".pth", ".onnx", ".ckpt", ".safetensors"}


def _zip(files: list[tuple[Path, str]], dest: Path) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, arc in files:
            z.write(src, arc)
    return dest


def package_outputs(phase_name: str, include_weights: bool = True, show: bool = True) -> dict[str, Path]:
    out_dir, res_dir = OUTPUT_DIR / phase_name, RESEARCH_DIR / phase_name
    dest = ensure(WORKING_DIR / "downloads")
    results, weights = [], []
    for root, prefix in ((res_dir, f"research/{phase_name}"), (out_dir, f"outputs/{phase_name}")):
        if not root.exists():
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file():
                item = (f, f"{prefix}/{f.relative_to(root).as_posix()}")
                (weights if f.suffix.lower() in WEIGHT_EXTS else results).append(item)
    made = {}
    if results:
        made["results"] = _zip(results, dest / f"{phase_name}_results.zip")
    if include_weights and weights:
        made["models"] = _zip(weights, dest / f"{phase_name}_models.zip")
    for k, p in made.items():
        print(f"{k:8s} {p}  ({p.stat().st_size / 2**20:.1f} MB)")
    if show and made:
        try:
            from IPython.display import FileLink, display

            for p in made.values():
                display(FileLink(os.path.relpath(p, os.getcwd())))
        except ImportError:
            pass
    return made
