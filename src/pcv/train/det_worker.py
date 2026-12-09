"""Subprocess entry for every detector job:  python -m pcv.train.det_worker <job.json>

Each job runs in its own process pinned to one GPU (CUDA_VISIBLE_DEVICES set by the parent) or to the
CPU, so two models train side by side on 2×T4 without sharing CUDA state, and benchmarks run in a
clean process. Progress goes to stdout as ``PCV|{json}`` lines (the parent tails the log file).

modes
    train    train -> best weights, then predictions (conf 0.001) on every split in job["predict_splits"]
    predict  predictions for job["paths"] -> job["pred_csv"]
    gpu      params, FLOPs, load time, end-to-end latency (bs 1, fp32 + fp16), batch-16 throughput, GPU memory
    cpu      optional: end-to-end CPU latency with job["threads"] threads, load time, cold start, RAM
Result / error: <out_dir>/<job_name>.result.json  or  <out_dir>/<job_name>.error.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def _predict_splits(job, det):
    import pandas as pd

    images = pd.read_csv(job["images_csv"])
    out = Path(job["out_dir"])
    for s in job.get("predict_splits", ["val", "test"]):
        paths = list(images[images.split == s].path)
        if not paths:
            continue
        t0 = time.time()
        det.predict_paths(paths, conf=float(job.get("conf", 0.001)), batch=int(job.get("predict_batch", 16))
                          ).to_csv(out / f"pred_{s}.csv", index=False)
        from ..models.detectors import event

        event("log", model=job["spec"]["name"], msg=f"predictions {s}: {len(paths)} images in {time.time() - t0:.0f}s")


def _timing(det, images, half: bool, runs: int, warmup: int = 5, cuda: bool = False):
    import numpy as np

    sync = None
    if cuda:
        import torch

        sync = torch.cuda.synchronize
    ts = []
    for k in range(warmup + runs):
        im = images[k % len(images)]
        t = time.perf_counter()
        det.infer([im], conf=0.25, half=half)
        if sync:
            sync()
        if k >= warmup:
            ts.append((time.perf_counter() - t) * 1e3)
    a = np.asarray(ts)
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "p90_ms": float(np.percentile(a, 90)),
            "p99_ms": float(np.percentile(a, 99))}


def _flops(core, S: int, device: str):
    import torch

    try:
        from torch.utils.flop_counter import FlopCounterMode

        m = core.eval()
        p = next(m.parameters())
        x = torch.zeros(1, 3, S, S, device=p.device, dtype=p.dtype)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            try:
                m(pixel_values=x)
            except TypeError:
                m(x)
        return fc.get_total_flops() / 1e9
    except Exception:
        return None


def _rss_mb() -> float:
    from ..eval.inference import _rss_mb as r

    return r()


def run(job: dict) -> dict:
    from ..data.detection import load_rgb
    from ..models import detectors as D

    spec, mode = job["spec"], job["mode"]
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "train":
        t0 = time.time()
        w = D.train(job)
        res = {"train_time_s": time.time() - t0, "weights": str(w)}
        det = D.load(spec, w, 0)
        _predict_splits(job, det)
        return res
    if mode == "predict":
        det = D.load(spec, job["weights"], 0 if job.get("device", "gpu") == "gpu" else "cpu")
        det.predict_paths(job["paths"], conf=float(job.get("conf", 0.001)), batch=int(job.get("predict_batch", 16))
                          ).to_csv(job["pred_csv"], index=False)
        return {"n": len(job["paths"])}
    S = int(spec.get("img_size", 640))
    images = [load_rgb(p, max_side=max(S * 2, 1280)) for p in job["paths"]]
    if mode == "gpu":
        import torch

        torch.backends.cudnn.benchmark = True  # fixed input size per model -> fastest cuDNN kernels
        torch.cuda.synchronize()
        t = time.perf_counter()
        det = D.load(spec, job["weights"], 0)
        torch.cuda.synchronize()
        r = {"gpu_name": torch.cuda.get_device_name(0), "gpu_load_s": time.perf_counter() - t}
        # before the first inference (ultralytics fuses conv+bn on its first predict)
        core = det.core()
        r.update({"params_M": sum(p.numel() for p in core.parameters()) / 1e6,
                  "size_mb": sum(p.numel() * p.element_size() for p in core.parameters()) / 2**20,
                  "gflops": _flops(core, S, "cuda")})
        torch.cuda.synchronize()
        t = time.perf_counter()
        det.infer([images[0]], conf=0.25)
        torch.cuda.synchronize()
        r["gpu_first_ms"] = (time.perf_counter() - t) * 1e3
        for half in (False, True):
            tag = "fp16" if half else "fp32"
            torch.cuda.reset_peak_memory_stats()
            t = _timing(det, images, half, int(job.get("runs", 50)), cuda=True)
            r.update({f"gpu_{tag}_e2e_{k}": v for k, v in t.items()})
            r[f"gpu_{tag}_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
            if det.last_speed:
                r.update({f"gpu_{tag}_speed_{k}_ms": float(v) for k, v in det.last_speed.items()})
        bs = int(job.get("batch", 16))
        batch = [images[k % len(images)] for k in range(bs)]
        det.infer(batch, conf=0.25, half=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        n = int(job.get("batch_runs", 5))
        for _ in range(n):
            det.infer(batch, conf=0.25, half=True)
        torch.cuda.synchronize()
        r["gpu_fp16_bs16_imgs_s"] = bs * n / (time.perf_counter() - t)
        return r
    if mode == "cpu":
        import torch

        th = int(job["threads"])
        torch.set_num_threads(th)
        rss0 = _rss_mb()
        t = time.perf_counter()
        det = D.load(spec, job["weights"], "cpu")
        load_s = time.perf_counter() - t
        rss1 = _rss_mb()
        extra = {}
        if job.get("flops"):  # before the first inference (ultralytics fuses conv+bn on first predict)
            core = det.core()
            extra = {"params_M": sum(p.numel() for p in core.parameters()) / 1e6,
                     "size_mb": sum(p.numel() * p.element_size() for p in core.parameters()) / 2**20,
                     "gflops": _flops(core, S, "cpu")}
        t = time.perf_counter()
        det.infer([images[0]], conf=0.25)
        first = (time.perf_counter() - t) * 1e3
        tm = _timing(det, images, False, int(job.get("runs", 15)), warmup=2)
        r = {f"cpu{th}_e2e_{k}": v for k, v in tm.items()}
        r.update({f"cpu{th}_first_ms": first, f"cpu{th}_load_s": load_s, f"cpu{th}_model_rss_mb": rss1 - rss0,
                  f"cpu{th}_rss_mb": _rss_mb(), **extra})
        return r
    raise ValueError(f"unknown mode {mode}")


def main() -> int:
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out_dir"])
    tag = job.get("job_name", job["mode"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        res = run(job)
        (out / f"{tag}.result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print("PCV|" + json.dumps({"kind": "done", "model": job["spec"]["name"], "mode": job["mode"]}), flush=True)
        return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{tag}.error.json").write_text(json.dumps({"error": repr(e), "traceback": tb}, indent=1),
                                               encoding="utf-8")
        print(tb, flush=True)
        print("PCV|" + json.dumps({"kind": "failed", "model": job["spec"]["name"], "mode": job["mode"],
                                   "error": repr(e)[:300]}), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
