"""Generic image-classifier training loop (reused by phase 1 and phase 3).

Features: AMP fp16 (T4 has no bf16), DataParallel on 2×T4, warmup + cosine LR,
optional frozen-backbone warm start, class-weighted CE with label smoothing,
early stopping on a monitored val metric, per-epoch history -> CSV.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval.metrics import binary_metrics
from ..models.classifiers import unwrap


def _set_backbone_trainable(model, trainable: bool) -> None:
    m = unwrap(model)
    head = m.get_classifier() if hasattr(m, "get_classifier") else None
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()
    for p in m.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def to_device(x, device):
    """Tensor, or dict / tuple of tensors (multi-input models), moved to `device`."""
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x.to(device, non_blocking=True)


def progress(iterable, desc: str = "", total: int | None = None, mode: str = "auto", leave: bool = False):
    """Live progress bar. mode: auto (widget in notebooks, text elsewhere) | text | off."""
    if mode == "off":
        return iterable
    try:
        if mode == "text":
            from tqdm import tqdm
        else:
            from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, total=total, leave=leave, dynamic_ncols=True, mininterval=0.5)


@np.errstate(all="ignore")
def predict_proba(model, loader, device, amp: bool = True, desc: str = "",
                  progress_mode: str = "off") -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (y_true, p_class1, mean CE loss)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    with torch.inference_mode():
        for x, y in progress(loader, desc or "eval", len(loader), progress_mode):
            x = to_device(x, device)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            n += len(y)
            ps.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
            ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(n, 1)


def train_classifier(model, loaders: dict, tcfg: dict, out_dir: str | Path, device, logger=None,
                     class_counts: dict | None = None, name: str = "model", on_epoch_end=None) -> pd.DataFrame:
    """Train and keep the best checkpoint (by ``tcfg['monitor']`` on val) at out_dir/best.pt.

    Live feedback: a progress bar per epoch (``tcfg['progress']``: auto|text|off), one log line per
    epoch, and ``on_epoch_end(history_df)`` (e.g. a live chart) after every epoch.
    Returns the per-epoch history DataFrame (also written to out_dir/history.csv).
    """
    import torch
    import torch.nn as nn

    log = logger.info if logger else print
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(tcfg.get("epochs", 20))
    lr = float(tcfg.get("lr", 3e-4))
    wd = float(tcfg.get("weight_decay", 0.05))
    warmup = float(tcfg.get("warmup_epochs", 1))
    freeze_epochs = int(tcfg.get("freeze_backbone_epochs", 0))
    monitor = tcfg.get("monitor", "roc_auc")
    mode = "min" if monitor in ("loss", "log_loss", "brier", "ece") else "max"
    patience = int(tcfg.get("patience", 6))
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    grad_clip = tcfg.get("grad_clip", 1.0)
    pmode = tcfg.get("progress", "auto")

    model = model.to(device)
    if tcfg.get("channels_last", True) and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)  # faster fp16 convs on tensor cores
    if device.type == "cuda" and torch.cuda.device_count() > 1 and tcfg.get("multi_gpu") == "dataparallel":
        model = nn.DataParallel(model)
        log(f"  [{name}] DataParallel on {torch.cuda.device_count()} GPUs")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    weight = None
    if tcfg.get("class_weighted_loss", True) and class_counts:
        tot = sum(class_counts.values())
        weight = torch.tensor([tot / (2 * class_counts.get(c, 1)) for c in (0, 1)], dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=float(tcfg.get("label_smoothing", 0.05)))

    opt = torch.optim.AdamW(unwrap(model).parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = max(1, len(loaders["train"]))
    total = epochs * steps_per_epoch
    warm = int(warmup * steps_per_epoch)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_epoch, best_vloss, bad, hist = None, -1, float("inf"), 0, []
    for ep in range(1, epochs + 1):
        frozen = ep <= freeze_epochs
        _set_backbone_trainable(model, not frozen)
        model.train()
        t0 = time.perf_counter()
        loss_sum, correct, n = 0.0, 0, 0
        bar = progress(loaders["train"], f"{name} ep {ep}/{epochs}" + (" [head only]" if frozen else ""),
                       len(loaders["train"]), pmode)
        for step, (x, y) in enumerate(bar):
            x = to_device(x, device)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(unwrap(model).parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
            if hasattr(bar, "set_postfix") and (step % 5 == 0 or step == len(loaders["train"]) - 1):
                bar.set_postfix(loss=f"{loss_sum / n:.4f}", acc=f"{correct / n:.3f}",
                                lr=f"{opt.param_groups[0]['lr']:.1e}", refresh=False)
        train_time = time.perf_counter() - t0

        yv, pv, vloss = predict_proba(model, loaders["val"], device, amp, f"{name} ep {ep} val", pmode)
        vm = binary_metrics(yv, pv, 0.5)
        row = {
            "epoch": ep,
            "lr": opt.param_groups[0]["lr"],
            "backbone_frozen": frozen,
            "train_loss": loss_sum / max(n, 1),
            "train_acc": correct / max(n, 1),
            "val_loss": vloss,
            "val_acc": vm["accuracy"],
            "val_f1": vm["f1"],
            "val_roc_auc": vm["roc_auc"],
            "val_pr_auc": vm["pr_auc"],
            "val_recall": vm["recall"],
            "val_specificity": vm["specificity"],
            "epoch_time_s": time.perf_counter() - t0,
            "train_time_s": train_time,
            "gpu_mem_gb": (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else 0.0,
        }
        score = vloss if monitor == "loss" else vm.get(monitor, vm["roc_auc"])
        if np.isnan(score):
            score = -vloss  # degenerate val split: fall back to loss
        improved = best is None or (score < best if mode == "min" else score > best)
        # tie-break on val loss so a saturated AUC (=1.0) still picks the best-calibrated epoch
        if not improved and score == best:
            improved = vloss < best_vloss
        row["is_best"] = bool(improved)
        hist.append(row)
        if improved:
            best, best_epoch, best_vloss, bad = score, ep, vloss, 0
            torch.save(unwrap(model).state_dict(), out_dir / "best.pt")
        else:
            bad += 1
        pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)  # live on disk too
        if on_epoch_end is not None:
            try:
                on_epoch_end(pd.DataFrame(hist))
            except Exception as e:  # a display problem must never stop training
                log(f"  [{name}] (live view skipped: {e!r})")
        log(f"  [{name}] ep {ep:02d}/{epochs} loss {row['train_loss']:.4f}/{vloss:.4f} acc {row['train_acc']:.3f}/{vm['accuracy']:.3f} "
            f"f1 {vm['f1']:.3f} auc {vm['roc_auc']:.4f} lr {row['lr']:.2e} {row['epoch_time_s']:.0f}s {'*' if improved else ''}")
        if bad >= patience and ep > freeze_epochs:
            log(f"  [{name}] early stop at epoch {ep} (best {best_epoch})")
            break

    h = pd.DataFrame(hist)
    h.to_csv(out_dir / "history.csv", index=False)
    unwrap(model).load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu"))
    return h
