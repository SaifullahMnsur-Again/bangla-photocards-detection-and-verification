"""Detector backends behind one small interface (used inside det_worker subprocesses).

    backend "ultralytics": YOLO11 / YOLOv8 / RT-DETR (ultralytics package)
    backend "hf"         : RT-DETRv2 (Hugging Face transformers), trained by pcv.train.det_hf

    load(spec, weights, device)                 -> Detector
    Detector.infer(images, conf, half)          -> list of (xyxyn (n,4), score (n,), cls (n,)) per image
    Detector.predict_paths(paths, conf, ...)    -> DataFrame image_id, cls, score, x1, y1, x2, y2 (normalised)
    Detector.core()                             -> the nn.Module (params / FLOPs)

`images` are PIL RGB images (loaded with pcv.data.detection.load_rgb), so every backend gets the same
decoded pixels and end-to-end timings are comparable (preprocess + forward + postprocess).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PRED_COLS = ["image_id", "cls", "score", "x1", "y1", "x2", "y2"]


def event(kind: str, **data) -> None:
    """One machine-readable progress line for the parent notebook process."""
    print("PCV|" + json.dumps({"kind": kind, **data}, default=float), flush=True)


def arch_of(spec: dict) -> str:
    return spec.get("arch") or ("rtdetr" if "rtdetr" in str(spec.get("weights", "")).lower() else "yolo")


# ====================================================================== ultralytics
class UltraDetector:
    def __init__(self, spec: dict, weights, device):
        from ultralytics import RTDETR, YOLO

        self.spec = spec
        self.imgsz = int(spec.get("img_size", 640))
        self.device = device  # 0 / "cpu"
        self.model = (RTDETR if arch_of(spec) == "rtdetr" else YOLO)(str(weights))
        self.last_speed = None

    def core(self):
        return self.model.model

    def infer(self, images, conf: float = 0.25, half: bool = False, max_det: int = 300, iou: float = 0.7):
        arrs = [np.ascontiguousarray(np.asarray(im)[:, :, ::-1]) for im in images]  # ultralytics wants BGR arrays
        res = self.model.predict(arrs, imgsz=self.imgsz, conf=conf, iou=iou, max_det=max_det, device=self.device,
                                 half=half, verbose=False)
        out = []
        for r in res:
            b = r.boxes
            out.append((b.xyxyn.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
            self.last_speed = dict(r.speed)
        return out

    def predict_paths(self, paths, conf=0.001, half=False, batch=16, max_det=300, iou=0.7) -> pd.DataFrame:
        rows = []
        for i in range(0, len(paths), batch):
            chunk = [str(p) for p in paths[i:i + batch]]
            res = self.model.predict(chunk, imgsz=self.imgsz, conf=conf, iou=iou, max_det=max_det,
                                     device=self.device, half=half, verbose=False)
            for p, r in zip(chunk, res):
                b = r.boxes
                if b is None or len(b) == 0:
                    continue
                xy = b.xyxyn.cpu().numpy()
                rows.append(pd.DataFrame({"image_id": Path(p).name, "cls": b.cls.cpu().numpy().astype(int),
                                          "score": b.conf.cpu().numpy(), "x1": xy[:, 0], "y1": xy[:, 1],
                                          "x2": xy[:, 2], "y2": xy[:, 3]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PRED_COLS)


def ultra_train(job: dict) -> Path:
    """Train with ultralytics; per-epoch history.csv in the shared schema + PCV| events. -> best.pt"""
    import shutil

    from ultralytics import RTDETR, YOLO

    spec, out = job["spec"], Path(job["out_dir"])
    name = spec["name"]
    model = (RTDETR if arch_of(spec) == "rtdetr" else YOLO)(spec["weights"])
    rows, last = [], [time.time()]

    def on_epoch(tr):
        met = {k: float(v) for k, v in (getattr(tr, "metrics", None) or {}).items()}
        ep = int(tr.epoch) + 1
        # ultralytics fires on_fit_epoch_end once more after training, for the final validation of best.pt
        # (no validation losses, epoch counter already past the last epoch): not a training epoch.
        if rows and (ep <= rows[-1]["epoch"] or ep > int(tr.epochs) or not any(k.startswith("val/") for k in met)):
            final = {k.replace("/", "_"): v for k, v in met.items()}
            (out / "final_val_ultralytics.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
            return
        now = time.time()
        try:
            tl = {k: float(v) for k, v in tr.label_loss_items(tr.tloss, prefix="train").items()}
        except Exception:
            tl = {}
        lr = {k: float(v) for k, v in (getattr(tr, "lr", None) or {}).items()}
        vl = [v for k, v in met.items() if k.startswith("val/")]
        fit, best = getattr(tr, "fitness", None), getattr(tr, "best_fitness", None)
        r = {"epoch": ep,
             "train_loss": sum(tl.values()) if tl else np.nan,
             "val_loss": sum(vl) if vl else np.nan,
             "val_map50": met.get("metrics/mAP50(B)", np.nan),
             "val_map": met.get("metrics/mAP50-95(B)", np.nan),
             "val_precision": met.get("metrics/precision(B)", np.nan),
             "val_recall": met.get("metrics/recall(B)", np.nan),
             "lr": lr.get("lr/pg0", np.nan),
             "epoch_time_s": now - last[0],
             "is_best": bool(fit is not None and best is not None and float(fit) >= float(best) - 1e-12)}
        r.update({k.replace("/", "_"): v for k, v in tl.items()})
        r.update({k.replace("/", "_"): v for k, v in met.items() if k.startswith("val/")})
        last[0] = now
        rows.append(r)
        pd.DataFrame(rows).to_csv(out / "history.csv", index=False)
        event("epoch", model=name, epochs=int(tr.epochs), **{k: v for k, v in r.items() if not isinstance(v, bool)},
              best=r["is_best"])

    model.add_callback("on_fit_epoch_end", on_epoch)
    args = dict(data=job["data_yaml"], epochs=int(spec["epochs"]), imgsz=int(spec.get("img_size", 640)),
                batch=int(spec.get("batch", 16)), device=0, workers=int(job.get("workers", 2)), project=str(out),
                name="ultralytics", exist_ok=True, seed=int(job.get("seed", 42)), deterministic=False,
                patience=int(spec.get("patience", 25)), amp=bool(spec.get("amp", True)), cache=job.get("cache", "ram"),
                plots=True, verbose=False, val=True, fliplr=0.0)
    args.update(spec.get("args", {}) or {})
    model.train(**args)
    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.last)
    shutil.copyfile(best, out / "best.pt")
    return out / "best.pt"


# ====================================================================== hugging face RT-DETRv2
def resize_square(arr: np.ndarray, S: int, device):
    """HxWx3 uint8 array -> (3,S,S) float tensor in [0,255] on `device` (antialiased bilinear, on the GPU when
    available). The same function prepares training and inference images, so both see identical pixels."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=True).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=(S, S), mode="bilinear", align_corners=False, antialias=True)
    return t[0].clamp_(0, 255)


class HFDetector:
    def __init__(self, spec: dict, weights, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.spec = spec
        self.S = int(spec.get("img_size", 640))
        self.device = torch.device("cuda" if device != "cpu" and torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(str(weights))
        self.model = AutoModelForObjectDetection.from_pretrained(str(weights)).to(self.device).eval()
        self.last_speed = None

    def core(self):
        return self.model

    def to_tensor(self, images):
        """PIL images -> normalised (B,3,S,S) on the device; the S×S resize runs on the GPU."""
        import torch

        x = torch.stack([resize_square(np.asarray(im), self.S, self.device) for im in images])
        return self.normalise(x.div_(255))

    def normalise(self, x):
        import torch

        if getattr(self.proc, "do_normalize", False):
            m = torch.tensor(self.proc.image_mean, device=x.device).view(1, 3, 1, 1)
            s = torch.tensor(self.proc.image_std, device=x.device).view(1, 3, 1, 1)
            x = (x - m) / s
        return x

    def forward_post(self, x, conf: float, half: bool):
        """Normalised pixel tensor -> list of (xyxyn, score, cls)."""
        import torch

        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16,
                                                    enabled=half and self.device.type == "cuda"):
            out = self.model(pixel_values=x)
        out.logits = out.logits.float()
        out.pred_boxes = out.pred_boxes.float()
        ts = torch.ones((x.shape[0], 2), device=x.device)  # target size 1x1 -> normalised boxes
        res = self.proc.post_process_object_detection(out, threshold=conf, target_sizes=ts)
        return [(r["boxes"].clamp(0, 1).cpu().numpy(), r["scores"].cpu().numpy(), r["labels"].cpu().numpy().astype(int))
                for r in res]

    def infer(self, images, conf: float = 0.25, half: bool = False, **_):
        t0 = time.perf_counter()
        x = self.to_tensor(images)
        t1 = time.perf_counter()
        out = self.forward_post(x, conf, half)
        t2 = time.perf_counter()
        self.last_speed = {"preprocess": (t1 - t0) * 1e3, "inference+postprocess": (t2 - t1) * 1e3}
        return out

    def predict_paths(self, paths, conf=0.001, half=False, batch=16, **_) -> pd.DataFrame:
        from ..data.detection import load_rgb

        rows = []
        for i in range(0, len(paths), batch):
            chunk = list(paths[i:i + batch])
            res = self.infer([load_rgb(p, max_side=self.S * 2) for p in chunk], conf=conf, half=half)
            for p, (xy, sc, cl) in zip(chunk, res):
                if len(sc):
                    rows.append(pd.DataFrame({"image_id": Path(p).name, "cls": cl, "score": sc, "x1": xy[:, 0],
                                              "y1": xy[:, 1], "x2": xy[:, 2], "y2": xy[:, 3]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PRED_COLS)


# ====================================================================== dispatch
def load(spec: dict, weights, device):
    return (HFDetector if spec.get("backend") == "hf" else UltraDetector)(spec, weights, device)


def best_weights(spec: dict, model_dir: Path) -> Path:
    return Path(model_dir) / ("best_hf" if spec.get("backend") == "hf" else "best.pt")


def train(job: dict) -> Path:
    if job["spec"].get("backend") == "hf":
        from ..train.det_hf import hf_train

        return hf_train(job)
    return ultra_train(job)


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use: python -m pcv.train.det_worker <job.json>")
