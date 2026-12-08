"""Environment-aware paths. Never hardcode /kaggle/... anywhere else.

Override any root with env vars: PCV_INPUT_DIR, PCV_WORKING_DIR.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ON_KAGGLE = Path("/kaggle/input").is_dir()

INPUT_DIR = Path(os.environ.get("PCV_INPUT_DIR") or ("/kaggle/input" if ON_KAGGLE else REPO_ROOT / "dataset"))
WORKING_DIR = Path(os.environ.get("PCV_WORKING_DIR") or ("/kaggle/working" if ON_KAGGLE else REPO_ROOT))

OUTPUT_DIR = WORKING_DIR / "outputs"      # heavy artefacts: checkpoints, per-run files
RESEARCH_DIR = WORKING_DIR / "research"   # curated material for the journal paper
# big intermediate files (decoded image cache): kept OUT of /kaggle/working so they are not saved as output
CACHE_DIR = Path(os.environ.get("PCV_CACHE_DIR") or
                 (Path(tempfile.gettempdir()) / "pcv_cache" if ON_KAGGLE else WORKING_DIR / ".cache"))


def find_input(marker: str | list[str], hint: str | None = None, max_depth: int = 6) -> Path:
    """Find a directory under INPUT_DIR that contains every file/dir in ``marker``.

    ``hint`` (a path, absolute or relative to INPUT_DIR) is tried first. Kaggle mounts
    datasets at varying depths, so we search instead of assuming a layout.
    """
    markers = [marker] if isinstance(marker, str) else list(marker)

    def ok(p: Path) -> bool:
        return p.is_dir() and all((p / m).exists() for m in markers)

    if hint:
        for cand in (Path(hint), INPUT_DIR / hint, REPO_ROOT / hint):
            if ok(cand):
                return cand
    base_depth = len(INPUT_DIR.parts)
    for root, dirs, _ in os.walk(INPUT_DIR):
        p = Path(root)
        if len(p.parts) - base_depth > max_depth:
            dirs[:] = []
            continue
        if ok(p):
            return p
    raise FileNotFoundError(f"No directory with {markers} under {INPUT_DIR} (hint={hint!r})")


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
