"""Inference benchmarks for every trained model.

GPU (server side)
    latency + throughput for several batch sizes, fp32 and fp16, peak memory.
CPU (edge side) — measured in a FRESH spawned process (clean memory, no interference)
    model load time, first (cold) inference, latency median/p90/p99 at 1/2/4 threads,
    batch-8 throughput, resident memory of model + inference, host single-core GFLOPS
    (to rescale latencies to a slower target device: t_device ≈ t_host × GFLOPS_host / GFLOPS_device).
ONNX (deployment format for the edge gate)
    fp32 and dynamic-int8 size + single-thread latency + agreement with PyTorch on real test images.
Device impact ("does the gate disturb the user's device?")
    A simulated user app (CPU-bound work loop measured in 16.7 ms frames) runs pinned to one core
    while the gate runs single-threaded (a) continuously on the SAME core (worst case, single-core
    phone), (b) continuously on ANOTHER physical core (multi-core device), (c) at a realistic
    1 image/s on the same core. Reported: user-app slowdown, frames > 16.7 ms (jank), and the gate's
    own latency under contention. ``ux_verdict`` turns this into plain-language UX ratings.

Absolute CPU numbers depend on the host CPU (Kaggle Xeon); relative ordering and the
slowdown percentages are the transferable results.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

# NOTE: keep top-level imports light — spawned children import this module.


# ---------------------------------------------------------------- helpers
def _pin(core) -> bool:
    if core is None or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, {int(core)})
        return True
    except OSError:
        return False


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
        except Exception:
            return float("nan")


def _peak_rss_mb() -> float:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB
    except Exception:
        return float("nan")


def _pct(a, q):
    import numpy as np

    return float(np.percentile(np.asarray(a, dtype=float), q)) if len(a) else float("nan")


def _load_model(timm_name: str, ckpt: str):
    import torch

    from ..models.classifiers import create_classifier

    m = create_classifier(timm_name, 2, pretrained=False, drop_rate=0.0)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.eval()


def _parse_cpu_list(text: str) -> set[int]:
    out = set()
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def pick_cores() -> tuple[int, int | None, bool]:
    """(core for user app, core on a DIFFERENT physical core if possible, whether it is distinct)."""
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    a = cpus[0]
    sib = {a}
    try:
        sib = _parse_cpu_list(Path(f"/sys/devices/system/cpu/cpu{a}/topology/thread_siblings_list").read_text())
    except Exception:
        pass
    distinct = [c for c in cpus if c not in sib]
    if distinct:
        return a, distinct[0], True
    return a, (cpus[1] if len(cpus) > 1 else None), False


def _spawn():
    import multiprocessing as mp

    return mp.get_context("spawn")


def _recv(conn, timeout: float, what: str):
    if not conn.poll(timeout):
        raise TimeoutError(f"{what}: no answer within {timeout}s")
    return conn.recv()


# ---------------------------------------------------------------- GPU
def gpu_stats(model, img_size: int, batch_sizes=(1, 8, 32, 64), runs: int = 30, warmup: int = 5) -> dict:
    import numpy as np
    import torch

    from ..models.classifiers import unwrap

    if not torch.cuda.is_available():
        return {}
    dev = torch.device("cuda:0")
    m = unwrap(model).eval().to(dev).to(memory_format=torch.channels_last)
    out = {"gpu_name": torch.cuda.get_device_name(0)}
    for fp16 in (False, True):
        tag = "fp16" if fp16 else "fp32"
        for bs in batch_sizes:
            x = torch.randn(bs, 3, img_size, img_size, device=dev).contiguous(memory_format=torch.channels_last)
            try:
                torch.cuda.reset_peak_memory_stats(dev)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                    for _ in range(warmup):
                        m(x)
                    torch.cuda.synchronize(dev)
                    times = []
                    for _ in range(runs):
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record()
                        m(x)
                        e.record()
                        torch.cuda.synchronize(dev)
                        times.append(s.elapsed_time(e))
            except RuntimeError as err:  # OOM at large batch: record and continue
                out[f"gpu_{tag}_bs{bs}_error"] = repr(err)[:120]
                torch.cuda.empty_cache()
                continue
            med = float(np.median(times))
            out[f"gpu_{tag}_bs{bs}_ms"] = med
            out[f"gpu_{tag}_bs{bs}_p90_ms"] = _pct(times, 90)
            out[f"gpu_{tag}_bs{bs}_imgs_s"] = bs * 1000.0 / med
            out[f"gpu_{tag}_bs{bs}_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2**20
    big = max(batch_sizes)
    out["gpu_imgs_per_s"] = out.get(f"gpu_fp16_bs{big}_imgs_s")
    out["gpu_bs1_ms"] = out.get("gpu_fp16_bs1_ms")
    m.to("cpu")
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- CPU (isolated process)
def _cpu_child(conn, timm_name, ckpt, img_size, threads_list, runs, warmup):
    try:
        import numpy as np
        import torch

        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        rss0 = _rss_mb()
        t = time.perf_counter()
        model = _load_model(timm_name, ckpt)
        out = {"cpu_load_s": time.perf_counter() - t, "cpu_model_rss_mb": _rss_mb() - rss0}
        x = torch.randn(1, 3, img_size, img_size)
        with torch.inference_mode():
            torch.set_num_threads(1)
            t = time.perf_counter()
            model(x)
            out["cpu_first_infer_ms"] = (time.perf_counter() - t) * 1000
            for th in threads_list:
                torch.set_num_threads(int(th))
                for _ in range(warmup):
                    model(x)
                lat = []
                for _ in range(runs):
                    t = time.perf_counter()
                    model(x)
                    lat.append((time.perf_counter() - t) * 1000)
                out[f"cpu{th}_median_ms"] = float(np.median(lat))
                out[f"cpu{th}_mean_ms"] = float(np.mean(lat))
                out[f"cpu{th}_std_ms"] = float(np.std(lat))
                out[f"cpu{th}_p90_ms"] = _pct(lat, 90)
                out[f"cpu{th}_p99_ms"] = _pct(lat, 99)
                xb = torch.randn(8, 3, img_size, img_size)
                model(xb)
                t = time.perf_counter()
                n = max(2, runs // 6)
                for _ in range(n):
                    model(xb)
                out[f"cpu{th}_b8_imgs_s"] = 8 * n / (time.perf_counter() - t)
        out["cpu_infer_rss_mb"] = _rss_mb() - rss0
        out["cpu_peak_rss_mb"] = _peak_rss_mb()
        # host calibration: single-thread fp32 GEMM throughput
        torch.set_num_threads(1)
        a = torch.randn(512, 512)
        for _ in range(3):
            a @ a
        t = time.perf_counter()
        for _ in range(20):
            a @ a
        out["host_gflops_1t"] = 2 * 512 ** 3 * 20 / (time.perf_counter() - t) / 1e9
        conn.send(("ok", out))
    except Exception as e:
        conn.send(("err", repr(e)))


def cpu_stats(timm_name: str, ckpt, img_size: int, threads=(1, 2, 4), runs: int = 50, warmup: int = 5,
              timeout: float = 900) -> dict:
    ctx = _spawn()
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_cpu_child, args=(child, timm_name, str(ckpt), img_size, tuple(threads), runs, warmup),
                    daemon=True)
    p.start()
    try:
        status, payload = _recv(parent, timeout, "cpu benchmark")
    finally:
        p.join(5)
        if p.is_alive():
            p.terminate()
    if status != "ok":
        return {"cpu_error": payload}
    return payload


# ---------------------------------------------------------------- ONNX
def onnx_stats(model, img_size: int, out_dir, name: str, sample_x=None, int8: bool = True, runs: int = 50) -> dict:
    """fp32 export (+ optional dynamic int8), size, 1-thread latency, agreement on real images."""
    import numpy as np
    import torch

    from ..models.classifiers import export_onnx, unwrap

    out_dir = Path(out_dir)
    res = export_onnx(model, img_size, out_dir / f"{name}.onnx")
    if "onnx_path" not in res:
        return res
    try:
        import onnxruntime as ort
    except ImportError:
        return res

    def session(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def latency(sess):
        x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
        for _ in range(5):
            sess.run(None, {"image": x})
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            sess.run(None, {"image": x})
            ts.append((time.perf_counter() - t) * 1000)
        return float(np.median(ts)), _pct(ts, 90)

    def probs(sess, x):
        z = sess.run(None, {"image": x})[0]
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(1, keepdims=True))[:, 1]

    fp32 = session(res["onnx_path"])
    res["onnx_cpu1_median_ms"], res["onnx_cpu1_p90_ms"] = latency(fp32)
    xs = None
    if sample_x is not None and len(sample_x):
        xs = sample_x.numpy().astype(np.float32)
        with torch.inference_mode():
            pt = torch.softmax(unwrap(model).eval().cpu()(sample_x).float(), 1)[:, 1].numpy()
        p32 = probs(fp32, xs)
        res["onnx_vs_torch_max_abs_dprob"] = float(np.abs(p32 - pt).max())
        res["onnx_vs_torch_agreement"] = float(((p32 >= 0.5) == (pt >= 0.5)).mean())
    if int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q = out_dir / f"{name}.int8.onnx"
            quantize_dynamic(res["onnx_path"], str(q), weight_type=QuantType.QUInt8)
            res["onnx_int8_mb"] = q.stat().st_size / 2**20
            s8 = session(q)
            res["onnx_int8_cpu1_median_ms"], res["onnx_int8_cpu1_p90_ms"] = latency(s8)
            if xs is not None:
                p8 = probs(s8, xs)
                res["onnx_int8_agreement"] = float(((p8 >= 0.5) == (p32 >= 0.5)).mean())
                res["onnx_int8_max_abs_dprob"] = float(np.abs(p8 - p32).max())
        except Exception as e:
            res["onnx_int8_error"] = repr(e)[:200]
    return res


# ---------------------------------------------------------------- device impact
def _user_child(conn, core, duration, start_at, frame_ms=16.7):
    """Simulated foreground app: CPU-bound work; records how long each 'frame' of work takes."""
    pinned = _pin(core)
    buf = os.urandom(1 << 14)
    unit = 0
    # calibrate a work unit (~0.5 ms) before the start time
    t = time.perf_counter()
    for _ in range(200):
        hashlib.sha256(buf).digest()
    per = (time.perf_counter() - t) / 200
    per_frame = max(1, int(0.5e-3 / per))
    while time.time() < start_at:
        time.sleep(0.001)
    end = start_at + duration
    frames, ops = [], 0
    while time.time() < end:
        t = time.perf_counter()
        for _ in range(per_frame):
            hashlib.sha256(buf).digest()
        frames.append((time.perf_counter() - t) * 1000)
        ops += per_frame
        unit += 1
    import statistics

    conn.send({"ops_s": ops / duration, "frame_p99_ms": _pct(frames, 99), "frame_max_ms": max(frames) if frames else 0,
               "jank_pct": 100.0 * sum(f > frame_ms for f in frames) / max(1, len(frames)),
               "frame_median_ms": statistics.median(frames) if frames else 0, "pinned": pinned})


def _gate_child(conn, timm_name, ckpt, img_size):
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        model = _load_model(timm_name, ckpt)
        x = torch.randn(1, 3, img_size, img_size)
        with torch.inference_mode():
            for _ in range(5):
                model(x)
        conn.send("ready")
        while True:
            cmd = conn.recv()
            if cmd is None:
                break
            core, duration, interval_ms, start_at = cmd
            _pin(core)
            while time.time() < start_at:
                time.sleep(0.001)
            end = start_at + duration
            lat, busy = [], 0.0
            with torch.inference_mode():
                while time.time() < end:
                    t = time.perf_counter()
                    model(x)
                    d = time.perf_counter() - t
                    lat.append(d * 1000)
                    busy += d
                    if interval_ms:
                        rest = interval_ms / 1000 - d
                        if rest > 0:
                            time.sleep(max(0.0, min(rest, end - time.time())))
            conn.send({"n": len(lat), "median_ms": _pct(lat, 50), "p90_ms": _pct(lat, 90),
                       "busy_frac": busy / duration})
    except Exception as e:
        try:
            conn.send({"error": repr(e)})
        except Exception:
            pass


def device_impact(timm_name: str, ckpt, img_size: int, duration: float = 4.0, interval_ms: float = 1000.0,
                  timeout: float = 600) -> dict:
    ctx = _spawn()
    a, b, distinct = pick_cores()
    gp, gc_ = ctx.Pipe()
    gate = ctx.Process(target=_gate_child, args=(gc_, timm_name, str(ckpt), img_size), daemon=True)
    gate.start()
    out = {"impact_user_core": a, "impact_other_core": b, "impact_other_core_is_distinct_physical": distinct,
           "impact_duration_s": duration, "impact_realistic_interval_ms": interval_ms}
    try:
        msg = _recv(gp, timeout, "gate process start")
        if msg != "ready":
            return {"impact_error": str(msg)}

        def scenario(gate_core, interval, with_gate=True):
            up, uc = ctx.Pipe()
            start_at = time.time() + 2.5  # leave time for the user process to spawn
            user = ctx.Process(target=_user_child, args=(uc, a, duration, start_at), daemon=True)
            user.start()
            if with_gate:
                gp.send((gate_core, duration, interval, start_at))
            u = _recv(up, timeout, "user app")
            g = _recv(gp, timeout, "gate") if with_gate else None
            user.join(5)
            return u, g

        base, _ = scenario(None, 0, with_gate=False)
        out.update({"impact_user_baseline_ops_s": base["ops_s"], "impact_user_baseline_jank_pct": base["jank_pct"],
                    "impact_user_pinned": base["pinned"]})
        runs = [("same_core_cont", a, 0), ("same_core_1hz", a, interval_ms)]
        if b is not None:
            runs.append(("other_core_cont", b, 0))
        for tag, core, interval in runs:
            u, g = scenario(core, interval)
            out[f"impact_user_slowdown_{tag}_pct"] = 100.0 * (1 - u["ops_s"] / base["ops_s"])
            out[f"impact_user_jank_{tag}_pct"] = u["jank_pct"]
            out[f"impact_user_frame_p99_{tag}_ms"] = u["frame_p99_ms"]
            out[f"impact_user_frame_max_{tag}_ms"] = u["frame_max_ms"]
            if g and "error" not in g:
                out[f"impact_gate_{tag}_median_ms"] = g["median_ms"]
                out[f"impact_gate_{tag}_p90_ms"] = g["p90_ms"]
                out[f"impact_gate_{tag}_busy_pct"] = 100.0 * g["busy_frac"]
                out[f"impact_gate_{tag}_n"] = g["n"]
    except Exception as e:
        out["impact_error"] = repr(e)[:200]
    finally:
        try:
            gp.send(None)
        except Exception:
            pass
        gate.join(5)
        if gate.is_alive():
            gate.terminate()
    return out


# ---------------------------------------------------------------- UX verdict
def ux_verdict(prof: dict) -> dict:
    """Plain-language rating (response-time limits: 100 ms feels instant, 1 s keeps the user's flow)."""
    out = {}
    lat = prof.get("cpu1_p90_ms")
    if lat is not None and lat == lat:
        out["ux_responsiveness"] = ("instant (<100 ms)" if lat < 100 else "fast (100-300 ms)" if lat < 300 else
                                    "noticeable (0.3-1 s)" if lat < 1000 else "slow (>1 s)")
    s = prof.get("impact_user_slowdown_same_core_1hz_pct")
    if s is not None and s == s:
        out["ux_background_impact"] = ("negligible (<5% slowdown)" if s < 5 else "minor (5-15%)" if s < 15 else
                                       "significant (>15%)")
    j = prof.get("impact_user_jank_same_core_1hz_pct")
    if j is not None and j == j:
        base = prof.get("impact_user_baseline_jank_pct", 0) or 0
        out["ux_extra_jank_pct"] = j - base
    mem = prof.get("cpu_infer_rss_mb")
    if mem is not None and mem == mem:
        out["ux_memory"] = "light (<100 MB)" if mem < 100 else "moderate (100-300 MB)" if mem < 300 else "heavy (>300 MB)"
    if out:
        out["ux_summary"] = "; ".join(f"{k[3:]}: {v}" for k, v in out.items() if isinstance(v, str))
    return out
