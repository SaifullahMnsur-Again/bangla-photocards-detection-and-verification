"""GPU-resident image pipeline (removes the CPU bottleneck on Kaggle's 4 vCPUs).

1. ``build_image_cache``: decode every sample ONCE (JPEG draft = DCT-domain downscale, very fast),
   crop if needed, resize to ``size``×``size`` uint8, in parallel over all CPU cores. Cached to disk
   so re-runs in the same session skip it. ~1 GB for 3.6k images at 320 px.
2. The cache is copied to each GPU once; ``GPUBatchLoader`` slices batches directly in GPU memory
   and applies per-sample augmentation on the GPU (random-resized-crop via affine grid_sample,
   flip, colour jitter, grayscale, blur, erasing). No DataLoader worker processes at all.

Eval batches are resized to the model's input with antialiasing, mirroring Resize((s, s)).
"""
from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- cache
def _load_resized(args) -> np.ndarray:
    path, x1, y1, x2, y2, size = args
    from PIL import Image

    im = Image.open(path)
    if x1 < 0 and im.format == "JPEG":
        im.draft("RGB", (size, size))  # decode at 1/2, 1/4, 1/8 scale (never below `size`)
    if im.mode in ("P", "LA", "RGBA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    if x1 >= 0:
        im = im.crop((int(x1), int(y1), int(x2), int(y2)))
    im = im.resize((size, size), Image.BILINEAR, reducing_gap=2.0)
    return np.asarray(im, dtype=np.uint8)


def build_image_cache(gdf: pd.DataFrame, size: int, cache_dir: Path, workers: int | None = None,
                      log=print) -> np.ndarray:
    """(N, size, size, 3) uint8 aligned with gdf row order."""
    from ..train.classifier import progress

    jobs = [(r.path, int(r.x1), int(r.y1), int(r.x2), int(r.y2), size) for r in gdf.itertuples(index=False)]
    key = hashlib.md5(("|".join(f"{j[0]}:{j[1]}:{j[2]}:{j[3]}:{j[4]}" for j in jobs) + f"#{size}").encode()).hexdigest()[:16]
    f = Path(cache_dir) / f"images_{size}px_{len(jobs)}_{key}.npy"
    if f.exists():
        arr = np.load(f)
        log(f"[cache] loaded {arr.shape} from {f.name}")
        return arr
    workers = workers or os.cpu_count() or 4
    arr = np.empty((len(jobs), size, size, 3), dtype=np.uint8)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, a in enumerate(progress(ex.map(_load_resized, jobs, chunksize=16), f"decode+resize ({workers} procs)",
                                       len(jobs), "auto", leave=True)):
            arr[i] = a
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, arr)
    log(f"[cache] built {arr.shape} ({arr.nbytes / 2**30:.2f} GB) -> {f}")
    return arr


# ---------------------------------------------------------------- GPU augmentation
def _rand(g, n, lo, hi, device):
    import torch

    return lo + (hi - lo) * torch.rand(n, generator=g, device=device)


def gpu_augment(x, out_size: int, aug: dict, g):
    """x: (B,3,S,S) float in [0,1] on GPU -> (B,3,out,out) augmented, still in [0,1]."""
    import torch
    import torch.nn.functional as F

    B, dev = x.shape[0], x.device
    # random resized crop (+ optional flip) as one affine warp per sample
    s_lo, s_hi = aug.get("rrc_scale", (0.6, 1.0))
    r_lo, r_hi = aug.get("rrc_ratio", (0.7, 1.4))
    area = _rand(g, B, s_lo, s_hi, dev)
    logr = _rand(g, B, math.log(r_lo), math.log(r_hi), dev)
    ratio = torch.exp(logr)
    w = torch.sqrt(area * ratio).clamp(max=1.0)
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = (torch.rand(B, generator=g, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, generator=g, device=dev) * 2 - 1) * (1 - h)
    sx = w.clone()
    if aug.get("hflip", 0) > 0:
        flip = torch.rand(B, generator=g, device=dev) < aug["hflip"]
        sx = torch.where(flip, -sx, sx)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx, cx, h, cy
    grid = F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    gray_w = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)
    cj = aug.get("color_jitter", 0.3)
    if cj > 0:
        apply = (torch.rand(B, generator=g, device=dev) < 0.8).view(B, 1, 1, 1)
        b = _rand(g, B, 1 - cj, 1 + cj, dev).view(B, 1, 1, 1)
        c = _rand(g, B, 1 - cj, 1 + cj, dev).view(B, 1, 1, 1)
        s = _rand(g, B, 1 - cj, 1 + cj, dev).view(B, 1, 1, 1)
        y = x * b
        m = (y * gray_w).sum(1, keepdim=True).mean((2, 3), keepdim=True)
        y = (y - m) * c + m
        gr = (y * gray_w).sum(1, keepdim=True)
        y = ((y - gr) * s + gr).clamp(0, 1)
        x = torch.where(apply, y, x)
    p = aug.get("grayscale", 0.05)
    if p > 0:
        m = (torch.rand(B, generator=g, device=dev) < p).view(B, 1, 1, 1)
        x = torch.where(m, (x * gray_w).sum(1, keepdim=True).expand_as(x), x)
    p = aug.get("blur", 0.1)
    if p > 0:
        sig = _rand(g, B, 0.1, 1.5, dev)
        k = torch.arange(5, device=dev, dtype=x.dtype) - 2
        k1 = torch.exp(-(k.view(1, 5) ** 2) / (2 * sig.view(B, 1) ** 2))
        k1 = k1 / k1.sum(1, keepdim=True)
        k2 = (k1.view(B, 5, 1) * k1.view(B, 1, 5)).repeat_interleave(3, 0).unsqueeze(1)  # (B*3,1,5,5)
        y = F.conv2d(F.pad(x.reshape(1, B * 3, out_size, out_size), (2, 2, 2, 2), mode="reflect"), k2, groups=B * 3)
        m = (torch.rand(B, generator=g, device=dev) < p).view(B, 1, 1, 1)
        x = torch.where(m, y.view(B, 3, out_size, out_size), x)
    return x


def gpu_erase(x, p: float, g):
    """Random erasing on the normalised batch (fills with 0 = dataset mean)."""
    import torch

    if p <= 0:
        return x
    B, _, H, W = x.shape
    dev = x.device
    area = _rand(g, B, 0.02, 0.33, dev) * H * W
    ratio = torch.exp(_rand(g, B, math.log(0.3), math.log(3.3), dev))
    eh = torch.sqrt(area * ratio).clamp(max=H)
    ew = torch.sqrt(area / ratio).clamp(max=W)
    y0 = torch.rand(B, generator=g, device=dev) * (H - eh)
    x0 = torch.rand(B, generator=g, device=dev) * (W - ew)
    ys = torch.arange(H, device=dev).view(1, H, 1)
    xs = torch.arange(W, device=dev).view(1, 1, W)
    box = ((ys >= y0.view(B, 1, 1)) & (ys < (y0 + eh).view(B, 1, 1)) &
           (xs >= x0.view(B, 1, 1)) & (xs < (x0 + ew).view(B, 1, 1)))
    use = (torch.rand(B, generator=g, device=dev) < p).view(B, 1, 1)
    return x.masked_fill((box & use).unsqueeze(1), 0.0)


# ---------------------------------------------------------------- loader
class GPUBatchLoader:
    """Iterates (x, y) batches built from a GPU-resident uint8 cache. Drop-in for a DataLoader."""

    def __init__(self, cache_gpu, labels, indices, batch_size: int, img_size: int, mean, std, train: bool,
                 aug: dict | None = None, seed: int = 42, balanced: bool = False, channels_last: bool = True):
        import torch

        self.cache = cache_gpu
        self.dev = cache_gpu.device
        self.idx = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long).to(self.dev)
        self.bs, self.size, self.train = batch_size, img_size, train
        self.aug = dict(aug or {})
        self.mean = torch.tensor(mean, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.dev).view(1, 3, 1, 1)
        self.balanced = balanced
        self.channels_last = channels_last
        self.cpu_gen = torch.Generator().manual_seed(seed)
        self.gpu_gen = torch.Generator(device=self.dev)
        self.gpu_gen.manual_seed(seed)
        self.drop_last = train and len(self.idx) > batch_size

    def __len__(self) -> int:
        n = len(self.idx)
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def _order(self):
        import torch

        n = len(self.idx)
        if not self.train:
            return self.idx
        if self.balanced:
            lab = self.labels[self.idx.to(self.dev)].cpu()
            counts = torch.bincount(lab, minlength=2).clamp(min=1).double()
            w = (1.0 / counts)[lab]
            return self.idx[torch.multinomial(w, n, replacement=True, generator=self.cpu_gen)]
        return self.idx[torch.randperm(n, generator=self.cpu_gen)]

    def __iter__(self):
        import torch
        import torch.nn.functional as F

        order = self._order().to(self.dev)
        for b in range(len(self)):
            bi = order[b * self.bs:(b + 1) * self.bs]
            x = self.cache[bi].permute(0, 3, 1, 2).float().div_(255)
            if self.train:
                x = gpu_augment(x, self.size, self.aug, self.gpu_gen)
            elif x.shape[-1] != self.size:
                x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
            x = (x - self.mean) / self.std
            if self.train:
                x = gpu_erase(x, self.aug.get("erasing", 0.0), self.gpu_gen)
            if self.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            yield x, self.labels[bi]


def make_gpu_loaders(cache_gpu, gdf: pd.DataFrame, img_size: int, mean, std, batch_size: int, aug: dict | None,
                     seed: int = 42, balanced: bool = False, channels_last: bool = True, eval_batch_mult: int = 2):
    labels = gdf.label.to_numpy()
    out = {}
    for split in ("train", "val", "test"):
        idx = np.where(gdf.split.to_numpy() == split)[0]
        train = split == "train"
        out[split] = GPUBatchLoader(cache_gpu, labels, idx, batch_size if train else batch_size * eval_batch_mult,
                                    img_size, mean, std, train, aug, seed, balanced and train, channels_last)
    return out
