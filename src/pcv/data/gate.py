"""Binary "is this a news photocard?" dataset for the A1 (edge) and A2 (server) gates.

Primary source: ``photocard-or-not-dataset``
    <root>/news_photocard/*.jpg   -> label 1
    <root>/non_photocard/*.jpg    -> label 0
    No predefined split. File names reveal where an image came from ("family"):
      batch_*_image_*_<outlet>_*            -> v1-outlets   (also in classification-detection-dataset-v1)
      facebook-phase-1_(is|not)_photocard_* -> facebook-phase-1
      facebook_phase_2_(is|not)_photocard_* -> facebook-phase-2
      anything else                         -> other

Cleaning (reported, never silent)
    * exact duplicates (md5) collapse to one sample
    * the same image under both labels = label conflict -> ``conflict_policy``
      (drop | positive | negative); the list is written for manual review

Split
    * seeded split stratified by (label, family), 70/15/15 by default (exact split saved for reproducibility)

Optional extras (off by default): v1 inner-photo crops as hard negatives, external folders.
Every sample keeps ``origin`` (label/family) and ``source`` (outlet/account) for per-group analysis.
"""
from __future__ import annotations

import glob
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import INPUT_DIR, REPO_ROOT, find_input
from .photocards import CLS, IMG_EXTS

COLUMNS = ["path", "label", "split", "origin", "family", "source", "group", "x1", "y1", "x2", "y2"]
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- helpers
def family_of(name: str) -> tuple[str, str]:
    """File name -> (family, account/outlet)."""
    s = Path(name).stem
    m = re.match(r"batch_\d+_image_\d+_([^_]+)_", s)
    if m:
        return "v1-outlets", m.group(1)
    m = re.match(r"facebook[-_]phase[-_](\d+)_(?:is|not)_photocard_\d+_(.+?)_\d+_\d+$", s)
    if m:
        return f"facebook-phase-{m.group(1)}", m.group(2)
    return "other", "unknown"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_files(paths: list[str], cache_dir: Path | None = None, workers: int = 32, log=print) -> list[str]:
    """MD5 of many files, read in parallel threads (I/O bound: Kaggle's input disk is slow sequentially).
    Results are cached by (path, size, mtime) so a re-run in the same session is instant."""
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor

    keys = []
    for p in paths:
        st = os.stat(p)
        keys.append(f"{p}|{st.st_size}|{int(st.st_mtime)}")
    cache_f = None
    known: dict = {}
    if cache_dir is not None:
        digest = hashlib.md5(chr(10).join(keys).encode()).hexdigest()[:16]
        cache_f = Path(cache_dir) / f"md5_{digest}.json"
        if cache_f.exists():
            known = json.loads(cache_f.read_text())
    todo = [i for i, k in enumerate(keys) if k not in known]
    if todo:
        from ..train.classifier import progress

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, h in zip(todo, progress(ex.map(lambda i: _md5(Path(paths[i])), todo), "md5 (duplicate check)",
                                           len(todo), "auto", leave=True)):
                known[keys[i]] = h
        if cache_f is not None:
            cache_f.parent.mkdir(parents=True, exist_ok=True)
            cache_f.write_text(json.dumps(known))
    else:
        log(f"[gate] md5 cache hit ({len(keys)} files)")
    return [known[k] for k in keys]


def _hash_split(s: str, seed: int, ratios=(0.7, 0.15, 0.15)) -> str:
    u = int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u < ratios[0] else "val" if u < ratios[0] + ratios[1] else "test"


def _resolve_external(path: str) -> list[Path]:
    """`path` may be absolute, relative to INPUT_DIR / repo, or a glob pattern."""
    for c in (path, str(INPUT_DIR / path), str(REPO_ROOT / path)):
        if any(ch in c for ch in "*?["):
            hits = [Path(p) for p in glob.glob(c, recursive=True)]
            files = [h for h in hits if h.is_file() and h.suffix.lower() in IMG_EXTS]
            for d in (h for h in hits if h.is_dir()):
                files += [f for f in d.rglob("*") if f.suffix.lower() in IMG_EXTS]
            if files:
                return sorted(set(files))
        elif Path(c).is_dir():
            return sorted(f for f in Path(c).rglob("*") if f.suffix.lower() in IMG_EXTS)
    return []


# ---------------------------------------------------------------- primary dataset
def resolve_photocard_or_not(dcfg: dict) -> Path:
    dirs = list(dcfg.get("class_dirs", {"news_photocard": 1, "non_photocard": 0}))
    return find_input(dirs, hint=dcfg.get("root_hint"))


def scan_photocard_or_not(root: Path, dcfg: dict, log=print, cache_dir: Path | None = None
                          ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (clean samples, conflicts table, cleaning report)."""
    class_dirs = dcfg.get("class_dirs", {"news_photocard": 1, "non_photocard": 0})
    rows = []
    for d, label in class_dirs.items():
        for f in sorted((root / d).rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                fam, acc = family_of(f.name)
                rows.append(dict(path=str(f), name=f.name, label=int(label), family=fam, source=acc))
    df = pd.DataFrame(rows)
    rep = {"root": str(root), "n_files": int(len(df)), "files_per_class": df.label.value_counts().to_dict()}

    if dcfg.get("dedup", True):
        df["group"] = hash_files(df.path.tolist(), cache_dir, log=log)
    else:
        df["group"] = df["name"]
    labels_per_group = df.groupby("group").label.nunique()
    conflict_groups = set(labels_per_group[labels_per_group > 1].index)
    conflicts = df[df.group.isin(conflict_groups)].sort_values(["group", "label"])
    policy = dcfg.get("conflict_policy", "drop")
    if policy == "drop":
        df = df[~df.group.isin(conflict_groups)]
    elif policy in ("positive", "negative"):
        keep = 1 if policy == "positive" else 0
        df = df[~df.group.isin(conflict_groups) | (df.label == keep)]
    else:
        raise ValueError(f"conflict_policy must be drop|positive|negative, got {policy!r}")
    n_before = len(df)
    df = df.drop_duplicates("group", keep="first")
    rep.update(conflicting_images=len(conflict_groups), conflict_policy=policy,
               within_class_duplicates_removed=int(n_before - len(df)), n_clean=int(len(df)))
    log(f"[gate] {root.name}: {rep['n_files']} files -> {len(df)} clean | label conflicts: "
        f"{len(conflict_groups)} ({policy}) | duplicates removed: {rep['within_class_duplicates_removed']}")
    return df.reset_index(drop=True), conflicts.reset_index(drop=True), rep


def assign_splits(df: pd.DataFrame, ratios, seed: int) -> pd.DataFrame:
    """Seeded train/val/test split, stratified by (label, family)."""
    df = df.copy()
    df["split"] = None
    rng = np.random.default_rng(seed)
    for _, g in df.groupby(["label", "family"], sort=True):
        idx = g.sort_values("name").index.to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_tr = int(round(ratios[0] * n))
        n_va = int(round(ratios[1] * n))
        df.loc[idx[:n_tr], "split"] = "train"
        df.loc[idx[n_tr:n_tr + n_va], "split"] = "val"
        df.loc[idx[n_tr + n_va:], "split"] = "test"
    return df


# ---------------------------------------------------------------- builder
def build_gate_index(dcfg: dict, po_root: Path, seed: int = 42, logger=None,
                     v1_index: pd.DataFrame | None = None, cache_dir: Path | None = None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Returns (gate samples, report, label-conflict table).

    v1_index: full v1 index with boxes — only needed for the inner_photo extra.
    """
    log = logger.info if logger else print
    df, conflicts, rep = scan_photocard_or_not(po_root, dcfg, log, cache_dir)
    df = assign_splits(df, tuple(dcfg.get("split_ratios", (0.7, 0.15, 0.15))), seed)
    df["origin"] = np.where(df.label == 1, "photocard/", "non_photocard/") + df.family
    for c in ("x1", "y1", "x2", "y2"):
        df[c] = -1
    recs = [df[COLUMNS]]

    # ---- extra hard negatives: plain photo inside v1 cards (off by default)
    ip = dcfg.get("extras", {}).get("v1_inner_photo", {})
    if ip.get("enabled", False):
        if v1_index is None:
            log("[gate] v1_inner_photo enabled but v1 dataset not found — skipped")
        else:
            classes = [CLS[c] for c in ip.get("classes", ["image"])]
            out = []
            for r in v1_index.itertuples(index=False):
                cands = sorted((b for b in r.boxes if b.cls in classes and b.w * b.h <= ip.get("max_area", 0.92)),
                               key=lambda b: -b.w * b.h)[: ip.get("max_per_image", 1)]
                for b in cands:
                    x1, y1, x2, y2 = b.to_xyxy(r.width, r.height, pad=-0.02)
                    if min(x2 - x1, y2 - y1) >= ip.get("min_side_px", 96):
                        out.append(dict(path=r.path, label=0, split=r.split, origin="non_photocard/v1-inner-photo",
                                        family="v1-inner-photo", source=r.source, group=f"inner:{r.image_id}",
                                        x1=x1, y1=y1, x2=x2, y2=y2))
            recs.append(pd.DataFrame(out, columns=COLUMNS))
            log(f"[gate] extra v1 inner-photo negatives: {len(out)}")

    # ---- extra external negatives (off by default)
    rng = np.random.default_rng(seed)
    for ext in dcfg.get("extras", {}).get("external", []) or []:
        files = _resolve_external(ext["path"])
        if not files:
            log(f"[gate] external '{ext['name']}': nothing at {ext['path']!r} — skipped")
            continue
        mx = ext.get("max_images")
        if mx and len(files) > mx:
            files = [files[i] for i in sorted(rng.choice(len(files), size=mx, replace=False))]
        ratios = tuple(ext.get("split_ratios", (0.7, 0.15, 0.15)))
        lab = int(ext.get("label", 0))
        fam = f"external-{ext['name']}"
        recs.append(pd.DataFrame([dict(path=str(f), label=lab, split=_hash_split(str(f), seed, ratios),
                                       origin=("photocard/" if lab else "non_photocard/") + fam, family=fam,
                                       source=ext["name"], group=str(f), x1=-1, y1=-1, x2=-1, y2=-1)
                                  for f in files], columns=COLUMNS))
        log(f"[gate] external '{ext['name']}': {len(files)} images (label {lab})")

    g = pd.concat(recs, ignore_index=True)
    frac = dcfg.get("debug_fraction")
    if frac and frac < 1:
        # sample within every (split, origin) cell so small groups survive the debug subset
        g = pd.concat([x.sample(n=max(1, int(round(frac * len(x)))), random_state=seed)
                       for _, x in g.groupby(["split", "origin"], sort=True)])
        log(f"[gate] DEBUG subset: data.debug_fraction={frac} -> {len(g)} samples (remove it for the full run)")
    g = g.reset_index(drop=True)
    rep["final_counts"] = {f"{s}|{l}": int(n) for (s, l), n in g.groupby(["split", "label"]).size().items()}
    return g, rep, conflicts


def gate_summary(gdf: pd.DataFrame) -> pd.DataFrame:
    t = gdf.groupby(["origin", "split"]).size().unstack(fill_value=0)
    t = t.reindex(columns=[c for c in SPLITS if c in t.columns])
    t["total"] = t.sum(1)
    t.loc["TOTAL"] = t.sum()
    return t


# ---------------------------------------------------------------- torch part
def build_transforms(img_size: int, mean, std, train: bool, aug: dict | None = None):
    from torchvision import transforms as T

    aug = aug or {}
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if not train:
        return T.Compose([T.Resize((img_size, img_size), antialias=True), *norm])
    ops = [T.RandomResizedCrop(img_size, scale=tuple(aug.get("rrc_scale", (0.6, 1.0))),
                               ratio=tuple(aug.get("rrc_ratio", (0.7, 1.4))), antialias=True)]
    if aug.get("hflip", 0) > 0:
        ops.append(T.RandomHorizontalFlip(aug["hflip"]))
    if aug.get("color_jitter", 0.3) > 0:
        cj = aug.get("color_jitter", 0.3)
        ops.append(T.RandomApply([T.ColorJitter(cj, cj, cj, 0.05)], p=0.8))
    if aug.get("grayscale", 0.05) > 0:
        ops.append(T.RandomGrayscale(aug.get("grayscale", 0.05)))
    if aug.get("blur", 0.1) > 0:
        ops.append(T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=aug.get("blur", 0.1)))
    ops += norm
    if aug.get("erasing", 0.0) > 0:
        ops.append(T.RandomErasing(p=aug["erasing"]))
    return T.Compose(ops)


class GateDataset:
    """torch-style Dataset over a gate index DataFrame."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def load_pil(self, i: int):
        from PIL import Image

        r = self.df.iloc[i]
        img = Image.open(r.path)
        if img.mode in ("P", "LA", "RGBA"):  # flatten transparency on white, not black
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = img.convert("RGB")
        if r.x1 >= 0:
            img = img.crop((int(r.x1), int(r.y1), int(r.x2), int(r.y2)))
        return img

    def __getitem__(self, i: int):
        img = self.load_pil(i)
        x = self.transform(img) if self.transform else img
        return x, int(self.df.label.iat[i])


def make_loaders(gdf: pd.DataFrame, img_size: int, mean, std, batch_size: int, num_workers: int,
                 aug: dict | None = None, balanced_sampler: bool = False, seed: int = 42):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    loaders = {}
    for split in SPLITS:
        part = gdf[gdf.split == split]
        ds = GateDataset(part, build_transforms(img_size, mean, std, train=split == "train", aug=aug))
        kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=num_workers > 0)
        if split == "train":
            g = torch.Generator().manual_seed(seed)
            kw["drop_last"] = len(part) > batch_size  # avoid BatchNorm on a size-1 tail batch
            if balanced_sampler:
                counts = part.label.value_counts().to_dict()
                w = part.label.map(lambda y: 1.0 / counts[y]).to_numpy()
                sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(part), generator=g)
                loaders[split] = DataLoader(ds, sampler=sampler, **kw)
            else:
                loaders[split] = DataLoader(ds, shuffle=True, generator=g, **kw)
        else:
            loaders[split] = DataLoader(ds, shuffle=False, **kw)
    return loaders
