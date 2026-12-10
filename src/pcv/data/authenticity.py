"""Phase 3 data: real vs fake photocard from how the card LOOKS (design, finishing, editing quality).

Label: ``is_fake`` from classification-detection-dataset-v1/metadata.csv (1 = fake). The index, box cleaning
and image de-duplication are shared with phase 2 (``pcv.data.detection.build_det_index``).

Input views (each decoded once in parallel, cached as uint8 arrays on disk, then copied to each GPU):

    full      whole card, resized to size×size
    masked    whole card with the branding boxes (outlet name, logo, URL, QR code) filled with neutral grey,
              so a model must judge the design instead of reading the outlet's name
    patches   n native-resolution patches on a fixed grid (no down-scaling: keeps sharpness, compression and
              editing traces), branding boxes greyed as well
    crops     one crop per part class (largest box of that class), resized; missing parts are zeros + a flag

Design-quality features (for the gradient-boosting model): JPEG encoding (quantisation tables, chroma
sub-sampling, bytes per pixel), sharpness, noise, blockiness, colourfulness, flat-area share, and the layout
of the annotated parts (positions, sizes, margins, alignment, overlaps). No text and no outlet identity.
"""
from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .detection import load_rgb
from .photocards import CLASS_NAMES

BRANDING = ["source", "source_logo", "url", "qr_code"]
# design-feature groups: ENCODING = file / JPEG / size (how the file was exported: largely an outlet or platform
# fingerprint), PIXEL = visual finishing quality (template-agnostic), LAYOUT = where the parts sit (template-specific)
ENCODING = {"width", "height", "aspect", "megapixels", "file_kb", "bytes_per_pixel", "is_jpeg", "q_luma_mean",
            "q_chroma_mean", "q_luma_dc", "subsampling", "progressive"}
PIXEL = {"sharpness_lap_var", "noise_mad", "edge_density", "blockiness", "brightness_mean", "brightness_std",
         "colourfulness", "saturation_mean", "flat_block_share", "palette_colours_used", "dark_share", "bright_share"}


FEATURE_VERSION = 2
PQ_CLASSES = ["image", "title", "text", "date", "ad", "speaker", "source", "source_logo"]  # finishing per element
OCR_CLASSES = ["title", "text", "date", "ad", "speaker"]  # never the branding text (outlet name, URL)


def feature_group(col: str) -> str:
    """encoding | pixel | layout | part_quality | ocr | detector (by column name)."""
    if col in ENCODING:
        return "encoding"
    if col in PIXEL:
        return "pixel"
    if "_pq_" in col or col.startswith("pq_"):
        return "part_quality"
    if "_ocr_" in col:
        return "ocr"
    if "_det_" in col:
        return "detector"
    return "layout"


def feature_element(col: str) -> str:
    """The card element a feature describes (a part class), or 'whole card'."""
    c = col[2:] if col.startswith("n_") else col
    for name in sorted(CLASS_NAMES, key=len, reverse=True):  # source_logo before source
        if c == name or c.startswith(name + "_"):
            return name
    return "whole card"
FILL = (124, 116, 104)  # ImageNet mean colour: normalises to ~0, carries no information
VIEW_VERSION = 1


# ---------------------------------------------------------------- views
def _fill(a: np.ndarray, boxes, names) -> None:
    H, W = a.shape[:2]
    for n, x1, y1, x2, y2 in boxes:
        if n in names:
            a[max(0, int(y1)):min(H, int(math.ceil(y2))), max(0, int(x1)):min(W, int(math.ceil(x2)))] = FILL


def _render(job) -> np.ndarray:
    """One image -> uint8 array of the requested view (runs in a worker process)."""
    from PIL import Image

    path, W, H, kind, size, n, mask, boxes, classes, pad = job
    if kind == "full":
        im = load_rgb(path, max_side=max(size * 2, 512))  # JPEG draft decode, never below 2× the target
        sx, sy = im.size[0] / W, im.size[1] / H
        a = np.asarray(im, dtype=np.uint8).copy()
        _fill(a, _boxes_px_t(boxes, sx, sy), set(mask))
        return np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR, reducing_gap=2.0), dtype=np.uint8)
    im = load_rgb(path)
    sx, sy = im.size[0] / W, im.size[1] / H
    if kind == "patches":
        s = min(im.size)
        if s < size:  # tiny image: upscale so one patch fits (rare)
            f = size / s
            im = im.resize((math.ceil(im.size[0] * f), math.ceil(im.size[1] * f)), Image.BICUBIC)
            sx, sy = sx * f, sy * f
        a = np.asarray(im, dtype=np.uint8).copy()
        _fill(a, _boxes_px_t(boxes, sx, sy), set(mask))
        h, w = a.shape[:2]
        g = math.ceil(math.sqrt(n))
        ys = np.linspace(0, h - size, g).astype(int)
        xs = np.linspace(0, w - size, g).astype(int)
        pts = [(y, x) for y in ys for x in xs][:n]
        return np.stack([a[y:y + size, x:x + size] for y, x in pts])
    if kind == "crops":
        a = np.asarray(im, dtype=np.uint8)
        out = np.zeros((len(classes), size, size, 3), np.uint8)
        bx = _boxes_px_t(boxes, sx, sy)
        for k, c in enumerate(classes):
            cand = [b for b in bx if b[0] == c]
            if not cand:
                continue
            _, x1, y1, x2, y2 = max(cand, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
            pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
            x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
            x2, y2 = min(a.shape[1], int(math.ceil(x2 + pw))), min(a.shape[0], int(math.ceil(y2 + ph)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out[k] = np.asarray(Image.fromarray(a[y1:y2, x1:x2]).resize((size, size), Image.BILINEAR), np.uint8)
        return out
    raise ValueError(f"unknown view kind {kind!r}")


def _boxes_px_t(boxes, sx, sy):
    return [(n, x1 * sx, y1 * sy, x2 * sx, y2 * sy) for n, x1, y1, x2, y2 in boxes]


def view_jobs(images: pd.DataFrame, boxes: pd.DataFrame, v: dict) -> list[tuple]:
    by = {k: list(zip(g.name, g.x1, g.y1, g.x2, g.y2)) for k, g in boxes.groupby("image_id")}
    return [(r.path, int(r.width), int(r.height), v["kind"], int(v["size"]), int(v.get("n", 9)),
             tuple(v.get("mask", []) or []), by.get(r.image_id, []), tuple(v.get("classes", []) or []),
             float(v.get("pad", 0.04))) for r in images.itertuples(index=False)]


def build_view(images: pd.DataFrame, boxes: pd.DataFrame, v: dict, cache_dir: Path, log=print,
               workers: int | None = None) -> np.ndarray:
    """uint8 array aligned with `images` rows: (N,S,S,3) for full/masked, (N,n,S,S,3) patches, (N,K,S,S,3) crops."""
    from ..train.classifier import progress

    jobs = view_jobs(images, boxes, v)
    key = hashlib.md5((repr(jobs) + f"#v{VIEW_VERSION}").encode()).hexdigest()[:16]
    f = Path(cache_dir) / f"auth_{v['kind']}_{v['size']}_{len(jobs)}_{key}.npy"
    if f.exists():
        arr = np.load(f)
        log(f"[cache] view {v.get('name', v['kind'])} loaded {arr.shape} from {f.name}")
        return arr
    workers = workers or os.cpu_count() or 4
    first = _render(jobs[0])
    arr = np.empty((len(jobs), *first.shape), dtype=np.uint8)
    arr[0] = first
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, a in enumerate(progress(ex.map(_render, jobs[1:], chunksize=8), f"view {v.get('name', v['kind'])} {v['size']}px",
                                       len(jobs) - 1, "auto", leave=True), 1):
            arr[i] = a
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, arr)
    log(f"[cache] view {v.get('name', v['kind'])} built {arr.shape} ({arr.nbytes / 2**30:.2f} GB) -> {f.name}")
    return arr


def presence(images: pd.DataFrame, boxes: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """(N, K) float32: 1 if the image has a box of that class."""
    s = boxes.groupby("image_id").name.agg(set)
    return np.array([[float(c in s.get(i, set())) for c in classes] for i in images.image_id], np.float32)


# ---------------------------------------------------------------- GPU loaders
class PatchLoader:
    """(B, k, 3, S, S) batches from a (N, P, S, S, 3) uint8 GPU cache.
    Training: k random patches per image (no resizing: native-resolution detail is the signal).
    Evaluation: all P patches; the model averages its patch log-probabilities."""

    def __init__(self, cache_gpu, labels, indices, batch_size, mean, std, train, k_train=1, hflip=0.0, seed=42):
        import torch

        self.cache, self.dev = cache_gpu, cache_gpu.device
        self.idx = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long).to(self.dev)
        self.bs, self.train, self.k, self.hflip = batch_size, train, k_train, hflip
        self.mean = torch.tensor(mean, device=self.dev).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.dev).view(1, 1, 3, 1, 1)
        self.gen = torch.Generator().manual_seed(seed)
        self.drop_last = train and len(self.idx) > batch_size

    def __len__(self):
        n = len(self.idx)
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def __iter__(self):
        import torch

        order = (self.idx[torch.randperm(len(self.idx), generator=self.gen)] if self.train else self.idx).to(self.dev)
        P = self.cache.shape[1]
        for b in range(len(self)):
            bi = order[b * self.bs:(b + 1) * self.bs]
            if self.train:
                pick = torch.randint(0, P, (len(bi), self.k), generator=self.gen).to(self.dev)
                x = self.cache[bi.unsqueeze(1), pick]  # (B,k,S,S,3)
            else:
                x = self.cache[bi]
            x = x.permute(0, 1, 4, 2, 3).float().div_(255)
            if self.train and self.hflip > 0:
                flip = (torch.rand(len(bi), generator=self.gen) < self.hflip).to(self.dev)
                x = torch.where(flip.view(-1, 1, 1, 1, 1), x.flip(-1), x)
            yield (x - self.mean) / self.std, self.labels[bi]


class FusionLoader:
    """dict batches {full: (B,3,S,S), crops: (B,K,3,c,c), present: (B,K)} for the multi-stream model."""

    def __init__(self, full_gpu, crops_gpu, present, labels, indices, batch_size, img_size, mean, std, train,
                 aug=None, seed=42, channels_last=True):
        import torch

        from .gpu_loader import GPUBatchLoader

        self.full = GPUBatchLoader(full_gpu, labels, indices, batch_size, img_size, mean, std, train, aug, seed,
                                   False, channels_last)
        self.crops, self.dev = crops_gpu, crops_gpu.device
        self.present = torch.as_tensor(present, dtype=torch.float32).to(self.dev)
        self.mean = torch.tensor(mean, device=self.dev).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.dev).view(1, 1, 3, 1, 1)

    def __len__(self):
        return len(self.full)

    def __iter__(self):
        import torch

        from .gpu_loader import gpu_augment, gpu_erase

        full = self.full  # its sampler decides the order; crops follow the same indices
        order = full._order().to(full.dev)
        for b in range(len(full)):
            bi = order[b * full.bs:(b + 1) * full.bs]
            x = full.cache[bi].permute(0, 3, 1, 2).float().div_(255)
            if full.train:
                x = gpu_augment(x, full.size, full.aug, full.gpu_gen)
            elif x.shape[-1] != full.size:
                x = torch.nn.functional.interpolate(x, size=(full.size, full.size), mode="bilinear", antialias=True,
                                                    align_corners=False)
            x = (x - full.mean) / full.std
            if full.train:
                x = gpu_erase(x, full.aug.get("erasing", 0.0), full.gpu_gen)
            if full.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            c = (self.crops[bi].permute(0, 1, 4, 2, 3).float().div_(255) - self.mean) / self.std
            yield {"full": x, "crops": c, "present": self.present[bi]}, full.labels[bi]


# ---------------------------------------------------------------- design-quality features
def _jpeg_info(path) -> dict:
    from PIL import Image

    out = {"is_jpeg": 0.0, "q_luma_mean": np.nan, "q_chroma_mean": np.nan, "q_luma_dc": np.nan,
           "subsampling": np.nan, "progressive": np.nan}
    with Image.open(path) as im:
        if im.format != "JPEG":
            return out
        out["is_jpeg"] = 1.0
        q = getattr(im, "quantization", None) or {}
        if 0 in q:
            out["q_luma_mean"], out["q_luma_dc"] = float(np.mean(q[0])), float(q[0][0])
        if 1 in q:
            out["q_chroma_mean"] = float(np.mean(q[1]))
        try:
            from PIL import JpegImagePlugin

            out["subsampling"] = float(JpegImagePlugin.get_sampling(im))
        except Exception:
            pass
        out["progressive"] = float(bool(im.info.get("progressive") or im.info.get("progression")))
    return out


def _pixel_stats(a: np.ndarray) -> dict:
    """a: (H,W,3) uint8, ~768 px long side."""
    f = a.astype(np.float32)
    g = f @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    gx, gy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    edges = (gx[:-1, :] + gy[:, :-1]) > 40
    # blockiness: luminance jumps on the 8-px JPEG grid vs elsewhere
    col = gx.mean(0)
    on = col[7::8].mean() if len(col) > 8 else np.nan
    off = np.delete(col, np.arange(7, len(col), 8)).mean() if len(col) > 8 else np.nan
    rg, yb = f[..., 0] - f[..., 1], 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    mx, mn = f.max(-1), f.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    # flat (graphic-design) areas: 4×4 blocks with almost no variation
    h4, w4 = g.shape[0] // 4 * 4, g.shape[1] // 4 * 4
    blk = g[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).std(axis=(1, 3))
    q = (a[..., 0] // 32).astype(np.int32) * 64 + (a[..., 1] // 32) * 8 + a[..., 2] // 32
    return {
        "sharpness_lap_var": float(lap.var()),
        "noise_mad": float(np.median(np.abs(lap)) / 0.6745),
        "edge_density": float(edges.mean()),
        "blockiness": float(on / off) if off and off == off and off > 0 else np.nan,
        "brightness_mean": float(g.mean()), "brightness_std": float(g.std()),
        "colourfulness": float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),
        "saturation_mean": float(sat.mean()),
        "flat_block_share": float((blk < 2.0).mean()),
        "palette_colours_used": float(len(np.unique(q))),
        "dark_share": float((g < 30).mean()), "bright_share": float((g > 225).mean()),
    }


def _layout(boxes, W: int, H: int) -> dict:
    """Part layout from the annotated boxes (normalised): presence, size, position, margins, alignment, overlap."""
    out = {}
    for c in CLASS_NAMES:
        bb = [b for b in boxes if b[0] == c]
        out[f"n_{c}"] = float(len(bb))
        if bb:
            n, x1, y1, x2, y2 = max(bb, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
            out[f"{c}_area"] = (x2 - x1) * (y2 - y1) / (W * H)
            out[f"{c}_yc"] = (y1 + y2) / 2 / H
            out[f"{c}_xc"] = (x1 + x2) / 2 / W
            out[f"{c}_w"] = (x2 - x1) / W
            out[f"{c}_h"] = (y2 - y1) / H
        else:
            for k in ("area", "yc", "xc", "w", "h"):
                out[f"{c}_{k}"] = np.nan
    if boxes:
        a = np.array([b[1:] for b in boxes], np.float64)
        out["margin_left"] = a[:, 0].min() / W
        out["margin_top"] = a[:, 1].min() / H
        out["margin_right"] = 1 - a[:, 2].max() / W
        out["margin_bottom"] = 1 - a[:, 3].max() / H
        out["left_edge_std"] = float(np.std(a[:, 0] / W))
        out["centre_x_std"] = float(np.std((a[:, 0] + a[:, 2]) / 2 / W))
        x1, y1, x2, y2 = a.T
        iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
        ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
        inter = np.triu(iw * ih, 1)
        out["overlap_pairs"] = float((inter > 0).sum())
        out["box_coverage"] = float(((x2 - x1) * (y2 - y1)).sum() / (W * H))
        out["n_parts"] = float(len(boxes))
    return out


def _region_stats(g: np.ndarray, e: np.ndarray) -> dict:
    """g: grey crop (float), e: ELA crop (float). Sharpness, noise, contrast, ELA level."""
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return {"sharp": float(np.log1p(lap.var())), "noise": float(np.median(np.abs(lap)) / 0.6745),
            "contrast": float(np.percentile(g, 95) - np.percentile(g, 5)), "ela": float(e.mean())}


def _part_quality(path, boxes, W: int, H: int) -> dict:
    """Finishing quality of each card element relative to the whole card, and how consistent it is across elements.
    ELA (error level analysis): re-save at JPEG quality 90 and measure the change; edited / pasted regions usually
    respond differently from the rest of the image. Computed at native resolution (max side 2048)."""
    import io

    from PIL import Image

    im = load_rgb(path, max_side=2048)
    sx, sy = im.size[0] / W, im.size[1] / H
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    buf.seek(0)
    a = np.asarray(im, np.float32)
    ela = np.abs(a - np.asarray(Image.open(buf).convert("RGB"), np.float32)).mean(-1)
    g = a @ np.array([0.299, 0.587, 0.114], np.float32)
    glob = _region_stats(g, ela)
    out = {"pq_ela_global": glob["ela"]}
    sharp, elas = {}, {}
    for c in PQ_CLASSES:
        bb = [b for b in boxes if b[0] == c]
        if not bb:
            continue
        _, x1, y1, x2, y2 = max(bb, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
        x1, y1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
        x2, y2 = min(g.shape[1], int(np.ceil(x2 * sx))), min(g.shape[0], int(np.ceil(y2 * sy)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        r = _region_stats(g[y1:y2, x1:x2], ela[y1:y2, x1:x2])
        out[f"{c}_pq_sharp_rel"] = r["sharp"] - glob["sharp"]
        out[f"{c}_pq_noise_rel"] = r["noise"] / max(glob["noise"], 1e-6)
        out[f"{c}_pq_contrast"] = r["contrast"]
        out[f"{c}_pq_ela_rel"] = r["ela"] / max(glob["ela"], 1e-6)
        sharp[c], elas[c] = r["sharp"], r["ela"]
    if len(sharp) >= 2:
        out["pq_sharp_spread"] = float(np.std(list(sharp.values())))
        out["pq_ela_spread"] = float(np.std(list(elas.values())) / max(glob["ela"], 1e-6))
    if "image" in sharp and "title" in sharp:
        out["pq_photo_minus_title_sharp"] = sharp["image"] - sharp["title"]
        out["pq_photo_over_title_ela"] = elas["image"] / max(elas["title"], 1e-6)
    return out


def _text_stats(t: str) -> dict:
    t = "" if t is None or (isinstance(t, float) and t != t) else str(t)
    n = max(len(t.replace(" ", "")), 1)
    bn = sum("\u0980" <= ch <= "\u09ff" for ch in t)
    lat = sum(ch.isascii() and ch.isalpha() for ch in t)
    dig = sum(ch.isdigit() for ch in t)  # ASCII and Bengali digits
    words = t.split()
    return {"chars": float(len(t)), "bn_frac": bn / n, "latin_frac": lat / n, "digit_frac": dig / n,
            "symbol_frac": max(0.0, 1 - (bn + lat + dig) / n), "words": float(len(words)),
            "word_len": float(np.mean([len(w) for w in words])) if words else 0.0}


def detection_ocr_features(images: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """From phase-2 parts.csv (RT-DETR boxes + EasyOCR text), aligned with `images`:
    per element detector confidence and count; per non-branding element OCR confidence and text statistics."""
    rows = []
    by = {k: g for k, g in parts.groupby("image_id")}
    for iid in images.image_id:
        g = by.get(iid)
        r = {}
        for c in CLASS_NAMES:
            p = g[g.name == c] if g is not None else None
            r[f"{c}_det_n"] = float(len(p)) if p is not None else np.nan
            r[f"{c}_det_score"] = float(p.score.max()) if p is not None and len(p) else np.nan
            if c in OCR_CLASSES:
                if p is not None and len(p):
                    best = p.loc[p.score.idxmax()]
                    r[f"{c}_ocr_conf"] = float(best.ocr_conf) if pd.notna(best.ocr_conf) else np.nan
                    r.update({f"{c}_ocr_{k}": v for k, v in _text_stats(best.text).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def _features(job) -> dict:
    path, W, H, boxes = job
    import time

    t = time.perf_counter()
    d = {"width": float(W), "height": float(H), "aspect": W / H, "megapixels": W * H / 1e6}
    size = os.path.getsize(path)
    d["file_kb"] = size / 1024
    d["bytes_per_pixel"] = size / (W * H)
    d.update(_jpeg_info(path))
    im = load_rgb(path, max_side=768)
    d.update(_pixel_stats(np.asarray(im, np.uint8)))
    d.update(_layout(boxes, W, H))
    try:
        d.update(_part_quality(path, boxes, W, H))
    except Exception as e:  # one unreadable / odd image must not stop the feature extraction
        d["_pq_error"] = repr(e)[:200]
    d["_ms"] = (time.perf_counter() - t) * 1000
    return d


def design_features(images: pd.DataFrame, boxes: pd.DataFrame, cache_dir: Path, log=print,
                    workers: int | None = None) -> pd.DataFrame:
    """One row per image (aligned with `images`), cached on disk. Column `_ms` = extraction time per image."""
    from ..train.classifier import progress

    by = {k: list(zip(g.name, g.x1, g.y1, g.x2, g.y2)) for k, g in boxes.groupby("image_id")}
    jobs = [(r.path, int(r.width), int(r.height), by.get(r.image_id, [])) for r in images.itertuples(index=False)]
    key = hashlib.md5((repr(jobs) + f"#f{FEATURE_VERSION}").encode()).hexdigest()[:16]
    f = Path(cache_dir) / f"auth_features_{len(jobs)}_{key}.csv"
    if f.exists():
        log(f"[cache] design features loaded from {f.name}")
        return pd.read_csv(f)
    workers = workers or os.cpu_count() or 4
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(progress(ex.map(_features, jobs, chunksize=8), "design features", len(jobs), "auto", leave=True))
    df = pd.DataFrame(rows)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    log(f"[features] {df.shape[1] - 1} design features for {len(df)} images")
    return df
