"""RT-DETRv2 (Hugging Face transformers) fine-tuning loop for the 11 photocard part classes.

Runs inside a det_worker subprocess (one GPU). Images are decoded once into RAM at S×S (the RT-DETR
input is a plain S×S resize), batches are augmented on the GPU (random crop with box adjustment,
brightness / contrast / saturation jitter; no horizontal flip: mirrored text is unrealistic).
AdamW with a lower backbone LR, linear warm-up + cosine decay, fp16 AMP (automatically turned off if
the loss keeps overflowing), gradient clipping, EMA weights. Every epoch the EMA model is evaluated on
VALIDATION with the shared COCO-style evaluator (pcv.eval.det_metrics); best = highest val mAP50:95.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.detection import load_rgb
from ..data.photocards import CLASS_NAMES
from ..eval import det_metrics as DM
from ..models.detectors import PRED_COLS, event


def decode_all(paths, S: int, workers: int = 8, device=None) -> np.ndarray:
    """Decode (threads, libjpeg-turbo with draft downscale) and resize to S×S (GPU) -> (N,S,S,3) uint8."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from ..models.detectors import resize_square

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = np.empty((len(paths), S, S, 3), np.uint8)
    with ThreadPoolExecutor(workers) as ex:
        for i, im in enumerate(ex.map(lambda p: load_rgb(p, max_side=S * 2), paths)):
            out[i] = resize_square(np.asarray(im), S, device).round_().byte().permute(1, 2, 0).cpu().numpy()
    return out


class EMA:
    def __init__(self, model, decay: float = 0.9999, tau: float = 2000.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    def update(self, model):
        import torch

        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
                else:
                    v.copy_(msd[k])


def _augment(x, bxs, rng, aug: dict, S: int):
    """x (B,3,S,S) in [0,1] on GPU (modified in place); bxs: list of (n,5) [cls, xc, yc, w, h] normalised."""
    import torch
    import torch.nn.functional as F

    out = []
    for k in range(x.shape[0]):
        b = bxs[k]
        if len(b) and rng.random() < aug.get("crop_p", 0.5):
            s = rng.uniform(aug.get("crop_min_area", 0.6), 1.0)
            ar = math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
            cw, ch = min(1.0, math.sqrt(s * ar)), min(1.0, math.sqrt(s / ar))
            px0 = int(rng.uniform(0, 1 - cw) * S)
            py0 = int(rng.uniform(0, 1 - ch) * S)
            px1 = min(S, max(px0 + 16, px0 + int(round(cw * S))))
            py1 = min(S, max(py0 + 16, py0 + int(round(ch * S))))
            x0, y0, cw, ch = px0 / S, py0 / S, (px1 - px0) / S, (py1 - py0) / S
            xy = np.stack([b[:, 1] - b[:, 3] / 2, b[:, 2] - b[:, 4] / 2, b[:, 1] + b[:, 3] / 2, b[:, 2] + b[:, 4] / 2], 1)
            nb = (xy - [x0, y0, x0, y0]) / [cw, ch, cw, ch]
            nbc = nb.clip(0, 1)
            vis = ((nbc[:, 2] - nbc[:, 0]) * (nbc[:, 3] - nbc[:, 1])) / np.maximum(
                (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1]), 1e-9)
            keep = (vis >= aug.get("min_visible", 0.6)) & ((nbc[:, 2] - nbc[:, 0]) * S >= 2) & ((nbc[:, 3] - nbc[:, 1]) * S >= 2)
            if keep.any():
                x[k] = F.interpolate(x[k:k + 1, :, py0:py1, px0:px1], size=(S, S), mode="bilinear",
                                     align_corners=False)[0]
                nbc = nbc[keep]
                b = np.column_stack([b[keep, 0], (nbc[:, 0] + nbc[:, 2]) / 2, (nbc[:, 1] + nbc[:, 3]) / 2,
                                     nbc[:, 2] - nbc[:, 0], nbc[:, 3] - nbc[:, 1]])
        out.append(b)
    j = float(aug.get("color_jitter", 0.3))
    if j > 0:
        B, dev = x.shape[0], x.device
        x.mul_(torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - j, 1 + j))
        m = x.mean((1, 2, 3), keepdim=True)
        x.sub_(m).mul_(torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - j, 1 + j)).add_(m)
        g = x.mean(1, keepdim=True)
        x.sub_(g).mul_(torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - j, 1 + j)).add_(g)
        x.clamp_(0, 1)
    return x, out


def _targets(bxs, dev):
    import torch

    return [{"class_labels": torch.as_tensor(b[:, 0], dtype=torch.long, device=dev),
             "boxes": torch.as_tensor(b[:, 1:5], dtype=torch.float32, device=dev)} for b in bxs]


def _evaluate(det, model, X, bxs, ids, sizes, gt_px, bs: int, amp: bool):
    """EMA model on a decoded split -> (pred DataFrame normalised, mean loss, metrics summary)."""
    import torch

    rows, losses = [], []
    det.model = model
    for i in range(0, len(X), bs):
        x = det.normalise(torch.from_numpy(X[i:i + bs]).to(det.device).permute(0, 3, 1, 2).float().div_(255))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(pixel_values=x, labels=_targets(bxs[i:i + bs], det.device))
        if out.loss is not None and torch.isfinite(out.loss):
            losses.append(float(out.loss))
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        res = det.proc.post_process_object_detection(out, threshold=0.001,
                                                     target_sizes=torch.ones((x.shape[0], 2), device=det.device))
        for iid, r in zip(ids[i:i + bs], res):
            xy = r["boxes"].clamp(0, 1).cpu().numpy()
            if len(xy):
                rows.append(pd.DataFrame({"image_id": iid, "cls": r["labels"].cpu().numpy().astype(int),
                                          "score": r["scores"].cpu().numpy(), "x1": xy[:, 0], "y1": xy[:, 1],
                                          "x2": xy[:, 2], "y2": xy[:, 3]}))
    pred = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PRED_COLS)
    m = DM.match(gt_px, to_pixels(pred, sizes), ids, len(CLASS_NAMES))
    s = DM.evaluate(m, CLASS_NAMES, DM.best_f1_thresholds(m))["summary"]
    return pred, (float(np.mean(losses)) if losses else np.nan), s


def to_pixels(pred: pd.DataFrame, sizes: pd.DataFrame) -> pd.DataFrame:
    """Normalised xyxy -> pixel xyxy using images.width/height (indexed by image_id)."""
    p = pred.copy()
    if not len(p):
        return p
    w = sizes.width.reindex(p.image_id).to_numpy(dtype=float)
    h = sizes.height.reindex(p.image_id).to_numpy(dtype=float)
    p["x1"], p["x2"] = p.x1 * w, p.x2 * w
    p["y1"], p["y2"] = p.y1 * h, p.y2 * h
    return p


def hf_train(job: dict) -> Path:
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    from ..models.detectors import HFDetector

    spec, out = job["spec"], Path(job["out_dir"])
    name, S = spec["name"], int(spec.get("img_size", 640))
    images = pd.read_csv(job["images_csv"])
    boxes = pd.read_csv(job["boxes_csv"])
    sizes = images.set_index("image_id")[["width", "height"]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(job.get("seed", 42))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def split(s):
        im = images[images.split == s].reset_index(drop=True)
        by = {k: g for k, g in boxes[boxes.split == s].groupby("image_id")}
        bx = [by[i][["cls", "xc", "yc", "w", "h"]].to_numpy(dtype=np.float32) if i in by else np.zeros((0, 5), np.float32)
              for i in im.image_id]
        return im, bx

    tr_im, tr_bx = split("train")
    va_im, va_bx = split("val")
    t0 = time.time()
    Xtr = decode_all(list(tr_im.path), S, device=dev)
    Xva = decode_all(list(va_im.path), S, device=dev)
    event("log", model=name, msg=f"decoded {len(Xtr)} train + {len(Xva)} val images at {S}px in {time.time() - t0:.0f}s")
    gt_va = boxes[boxes.split == "val"][["image_id", "cls", "x1", "y1", "x2", "y2"]]

    id2label = {i: n for i, n in enumerate(CLASS_NAMES)}
    proc = AutoImageProcessor.from_pretrained(spec["weights"])
    model = AutoModelForObjectDetection.from_pretrained(
        spec["weights"], num_labels=len(CLASS_NAMES), id2label=id2label, label2id={v: k for k, v in id2label.items()},
        ignore_mismatched_sizes=True).to(dev)
    det = HFDetector.__new__(HFDetector)  # evaluation helper sharing preprocessing with inference
    det.spec, det.S, det.device, det.proc, det.model, det.last_speed = spec, S, dev, proc, model, None

    epochs, bs = int(spec["epochs"]), int(spec.get("batch", 16))
    lr, bb_mult = float(spec.get("lr", 1e-4)), float(spec.get("backbone_lr_mult", 0.1))
    wd, clip = float(spec.get("weight_decay", 1e-4)), float(spec.get("grad_clip", 0.1))
    patience = int(spec.get("patience", 15))
    amp = bool(spec.get("amp", True)) and dev.type == "cuda"
    aug = dict(spec.get("augment", {}) or {})
    bb = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": rest, "lr": lr, "base": lr}, {"params": bb, "lr": lr * bb_mult, "base": lr * bb_mult}],
                            weight_decay=wd)
    iters = max(1, len(Xtr) // bs)
    total = epochs * iters
    warm = max(1, min(int(spec.get("warmup_iters", 300)), total // 10))
    min_ratio = float(spec.get("min_lr_ratio", 0.05))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = EMA(model, float(spec.get("ema_decay", 0.9999)), float(spec.get("ema_tau", 2000)))
    loss_keys = ("loss_vfl", "loss_bbox", "loss_giou")

    rows, best_map, best_ep, it = [], -1.0, 0, 0
    for ep in range(1, epochs + 1):
        te = time.time()
        model.train()
        perm = rng.permutation(len(Xtr))
        run, comp, skipped = [], {k: [] for k in loss_keys}, 0
        for b in range(iters):
            idx = perm[b * bs:(b + 1) * bs]
            x = torch.from_numpy(Xtr[idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            x, bxs = _augment(x, [tr_bx[i] for i in idx], rng, aug, S)
            x = det.normalise(x)
            f = min(1.0, (it + 1) / warm) * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * it / total)))
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(pixel_values=x, labels=_targets(bxs, dev))
            loss = o.loss
            it += 1
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            run.append(float(loss))
            ld = getattr(o, "loss_dict", None) or {}
            for k in loss_keys:
                if k in ld:
                    comp[k].append(float(ld[k]))
        if amp and skipped > 0.2 * iters:
            amp = False
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            event("log", model=name, msg=f"epoch {ep}: {skipped}/{iters} non-finite fp16 losses -> AMP disabled")
        _, vloss, vs = _evaluate(det, ema.ema, Xva, va_bx, list(va_im.image_id), sizes, gt_va, bs * 2, amp)
        is_best = vs["map"] > best_map
        if is_best:
            best_map, best_ep = vs["map"], ep
            ema.ema.save_pretrained(out / "best_hf")
            proc.save_pretrained(out / "best_hf")
        r = {"epoch": ep, "train_loss": float(np.mean(run)) if run else np.nan, "val_loss": vloss,
             "val_map50": vs["map50"], "val_map": vs["map"], "val_precision": vs.get("precision", np.nan),
             "val_recall": vs.get("recall", np.nan), "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - te,
             "is_best": bool(is_best), "skipped_steps": skipped, "amp": amp}
        r.update({f"train_{k}": float(np.mean(v)) for k, v in comp.items() if v})
        rows.append(r)
        pd.DataFrame(rows).to_csv(out / "history.csv", index=False)
        event("epoch", model=name, epochs=epochs, **{k: v for k, v in r.items() if not isinstance(v, bool)}, best=is_best)
        if ep - best_ep >= patience:
            event("log", model=name, msg=f"early stop at epoch {ep} (best {best_ep}, val mAP {best_map:.4f})")
            break
    return out / "best_hf"
