"""Image-classifier factory (timm) + efficiency profiling (params, FLOPs, latency, ONNX)."""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np


def create_classifier(timm_name: str, num_classes: int = 2, pretrained: bool = True, drop_rate: float = 0.2, **kw):
    import timm

    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate, **kw)


def norm_stats(model) -> tuple[tuple, tuple]:
    """Mean/std the pretrained weights expect."""
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {}) or {}
    return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def count_params(model) -> dict:
    m = unwrap(model)
    total = sum(p.numel() for p in m.parameters())
    train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {"params": int(total), "params_M": total / 1e6, "trainable_params": int(train)}


def state_dict_size_mb(model) -> float:
    import torch

    buf = io.BytesIO()
    torch.save(unwrap(model).state_dict(), buf)
    return buf.tell() / 2**20


def count_flops(model, img_size: int) -> float | None:
    """GFLOPs (multiply-add counted as 2) for one image, via torch's FlopCounterMode."""
    import torch

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    m = unwrap(model).eval().cpu()
    x = torch.randn(1, 3, img_size, img_size)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(x)
        return fc.get_total_flops() / 1e9
    except Exception:
        return None


def cpu_latency(model, img_size: int, threads: int = 1, batch: int = 1, warmup: int = 5, runs: int = 30) -> dict:
    """Median/p90 CPU latency in ms. ``threads=1`` approximates a modest edge device;
    numbers are for *relative* ranking — absolute values depend on the host CPU."""
    import torch

    m = unwrap(model).eval().cpu()
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    x = torch.randn(batch, 3, img_size, img_size)
    times = []
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                m(x)
            for _ in range(runs):
                t = time.perf_counter()
                m(x)
                times.append((time.perf_counter() - t) * 1000)
    finally:
        torch.set_num_threads(prev)
    a = np.array(times)
    return {"median_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)), "threads": threads, "batch": batch}


def gpu_throughput(model, img_size: int, batch: int = 64, runs: int = 20) -> float | None:
    """Images/second on GPU with fp16 autocast (server-side capacity estimate)."""
    import torch

    if not torch.cuda.is_available():
        return None
    m = unwrap(model).eval().cuda()
    x = torch.randn(batch, 3, img_size, img_size, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(5):
            m(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            m(x)
        torch.cuda.synchronize()
    return batch * runs / (time.perf_counter() - t)


def export_onnx(model, img_size: int, path: str | Path, opset: int = 17) -> dict:
    """Export to ONNX (edge deployment target: onnxruntime-web / mobile). Returns size
    and, if onnxruntime is installed, single-thread latency."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = unwrap(model).eval().cpu()
    x = torch.randn(1, 3, img_size, img_size)
    out: dict = {}
    try:
        torch.onnx.export(m, x, str(path), input_names=["image"], output_names=["logits"], opset_version=opset,
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    except TypeError:  # older torch without the `dynamo` kwarg
        torch.onnx.export(m, x, str(path), input_names=["image"], output_names=["logits"], opset_version=opset,
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    except Exception as e:
        return {"onnx_error": repr(e)[:300]}
    out["onnx_path"] = str(path)
    out["onnx_mb"] = path.stat().st_size / 2**20
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        xin = x.numpy()
        for _ in range(5):
            sess.run(None, {"image": xin})
        ts = []
        for _ in range(30):
            t = time.perf_counter()
            sess.run(None, {"image": xin})
            ts.append((time.perf_counter() - t) * 1000)
        out["onnx_cpu1_median_ms"] = float(np.median(ts))
        ref = m(x).detach().numpy()
        out["onnx_max_abs_diff"] = float(np.abs(sess.run(None, {"image": xin})[0] - ref).max())
    except ImportError:
        pass
    except Exception as e:
        out["onnx_runtime_error"] = repr(e)[:300]
    return out


def profile_model(model, img_size: int, cpu_threads=(1, 4), gpu: bool = True) -> dict:
    prof = count_params(model)
    prof["size_mb_fp32"] = state_dict_size_mb(model)
    prof["gflops"] = count_flops(model, img_size)
    prof["img_size"] = img_size
    for t in cpu_threads:
        lat = cpu_latency(model, img_size, threads=t)
        prof[f"cpu{t}_median_ms"] = lat["median_ms"]
        prof[f"cpu{t}_p90_ms"] = lat["p90_ms"]
    if gpu:
        prof["gpu_imgs_per_s"] = gpu_throughput(model, img_size)
    return prof
