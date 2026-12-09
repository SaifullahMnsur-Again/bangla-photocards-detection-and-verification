"""PHASE 1 — A1 (edge) and A2 (server) "is this a news photocard?" gates.

Notebook flow (each step is one call):

    ctx = p1.prepare(cfg)              # data index, dataset stats + figures
    p1.run_tier(ctx, "edge")           # train/eval/profile every edge candidate
    p1.compare(ctx, "edge")            # leaderboard, Pareto, overlays, McNemar
    p1.run_tier(ctx, "server")
    p1.compare(ctx, "server")
    p1.finalize(ctx, edge="preferred", server="preferred")   # config choice | "auto" | a model name

Re-running is cheap: a model whose metrics.json already exists is loaded, not
retrained (set ``force: true`` in the config to retrain).
"""
from __future__ import annotations

import gc
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Cfg, save_config
from ..data.gate import (GateDataset, build_gate_index, build_transforms, gate_summary, make_loaders,
                         resolve_photocard_or_not)
from ..data.photocards import load_index, resolve_root
from ..eval import metrics as M
from ..paths import CACHE_DIR, OUTPUT_DIR, RESEARCH_DIR, ensure
from ..report.journal import Journal
from ..utils import get_device, get_logger, load_json, save_json, seed_everything
from ..viz import plots as P
from ..viz.style import figure_file

TIERS = ("edge", "server")
# reduced setting for a pipeline check (15 % of the data, 2 epochs, fewer bootstrap resamples)
QUICK_TEST = {"data.debug_fraction": 0.15, "train.epochs": 2, "eval.bootstrap": 100}
INFERENCE_VERSION = 2  # bump to re-run inference benchmarks on cached models


@dataclass
class Phase1:
    cfg: Cfg
    index: pd.DataFrame | None  # v1 index (only loaded when a v1-based extra is enabled)
    gdf: pd.DataFrame
    out: Path
    journal: Journal
    logger: object
    device: object
    results: dict = field(default_factory=dict)
    cache: np.ndarray | None = None          # (N, S, S, 3) uint8 decoded images, aligned with gdf rows
    _gpu_cache: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def cache_on(self, device):
        """The image cache as a uint8 tensor on `device` (copied once per GPU)."""
        import torch

        with self._lock:
            key = str(device)
            if key not in self._gpu_cache:
                self._gpu_cache[key] = torch.from_numpy(self.cache).to(device)
            return self._gpu_cache[key]


# ====================================================================== prepare
def prepare(cfg: Cfg) -> Phase1:
    name = cfg.get("phase_name", "phase1_gate")
    if cfg.get_path("data.debug_fraction"):
        name += "_debug"  # debug results must never be cached as / mixed with the real run
    out = ensure(OUTPUT_DIR / name)
    resumed = None
    if cfg.get("resume_from"):
        # <prev>/outputs/<phase> and its sibling <prev>/research/<phase>; copyfile -> writable copies
        src = Path(cfg.resume_from)
        if src.is_dir():
            shutil.copytree(src, out, dirs_exist_ok=True, copy_function=shutil.copyfile)
            rsrc = src.parents[1] / "research" / src.name
            if rsrc.is_dir():
                shutil.copytree(rsrc, RESEARCH_DIR / name, dirs_exist_ok=True, copy_function=shutil.copyfile)
            resumed = src
    logger = get_logger("pcv.phase1", out / "run.log")
    if cfg.get("resume_from"):
        logger.info(f"resumed from {resumed}" if resumed else f"resume_from {cfg.resume_from} not found — fresh start")
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    journal = Journal(RESEARCH_DIR / name)
    journal.environment()
    save_config(cfg, journal.root / "config_resolved.yaml")
    show = cfg.get_path("viz.show_dataset", True)
    from ..viz import panels as _panels

    _panels.configure(groups=cfg.get_path("viz.panel_groups", [1, 2, 3, 4]), pdf=cfg.get_path("viz.pdf", True),
                      show_panels=cfg.get_path("viz.show_panels", True))

    dcfg = cfg.data
    po_root = resolve_photocard_or_not(dcfg)
    logger.info(f"photocard-or-not dataset: {po_root}   device: {device}")
    v1_index = None
    if cfg.get_path("data.extras.v1_inner_photo.enabled", False):
        try:  # this optional extra needs the full v1 dataset (boxes) attached
            v1_index = load_index(resolve_root(cfg.get_path("data.v1_root_hint")))
        except FileNotFoundError:
            logger.warning("v1_inner_photo enabled but v1 dataset not attached — extra skipped")

    gdf, rep, conflicts = build_gate_index(dcfg, po_root, seed=cfg.get("seed", 42), logger=logger,
                                           v1_index=v1_index, cache_dir=CACHE_DIR)
    gdf.to_csv(out / "gate_index.csv", index=False)
    journal.json(rep, "gate_dataset_report", "dataset")
    if len(conflicts):
        journal.table(conflicts[["name", "folder", "label", "group"]], "label_conflicts", "dataset")
    splits = gdf.assign(file=gdf.path.map(lambda p: Path(p).name))[["file", "label", "split", "origin"]]
    journal.table(splits, "gate_splits", "dataset")  # exact split, for reproducibility
    comp = gate_summary(gdf)
    journal.table(comp.reset_index(), "gate_composition", "dataset")
    logger.info("gate dataset composition:\n" + comp.to_string())
    P.plot_gate_composition(gdf, journal.path("dataset", "gate_composition"), show)

    ds = GateDataset(gdf[gdf.split == "train"])
    rng = np.random.default_rng(0)
    groups = {}
    for origin, g in ds.df.groupby("origin"):
        groups[f"{'+' if g.label.iat[0] == 1 else '−'} {origin}"] = list(
            rng.choice(g.index, min(int(cfg.get_path("viz.samples_per_class", 8)), len(g)), replace=False))
    P.plot_sample_grid(ds, groups, journal.path("dataset", "gate_samples"), "Gate training samples", show)

    try:
        comp_txt = comp.to_markdown()
    except ImportError:  # tabulate not installed
        comp_txt = "```\n" + comp.to_string() + "\n```"
    journal.note("Gate dataset and cleaning",
                 f"Source: photocard-or-not-dataset ({rep['n_files']} files: {rep['files_per_class']}, 1 = photocard). "
                 f"Exact duplicates detected by MD5. {rep['conflicting_images']} images appear under BOTH labels "
                 f"(policy: {rep['conflict_policy']}; listed in dataset/label_conflicts.csv); "
                 f"{rep['within_class_duplicates_removed']} within-class duplicates removed; {rep['n_clean']} clean images.\n\n"
                 f"Split: seeded (seed {cfg.get('seed', 42)}) train/val/test {list(dcfg.get('split_ratios', [0.7, 0.15, 0.15]))}, "
                 "stratified by label; exact assignment in dataset/gate_splits.csv.\n\n"
                 f"Composition:\n\n{comp_txt}")
    cache = None
    if cfg.get_path("compute.gpu_pipeline", True) and device.type == "cuda":
        from ..data.gpu_loader import build_image_cache

        size = int(cfg.get_path("compute.cache_size", 320))
        biggest = max(sp["img_size"] for t in TIERS for sp in tier_specs(cfg, t))
        if biggest > size:
            logger.warning(f"compute.cache_size {size} < largest model input {biggest}: those models get upsampled images")
        cache = build_image_cache(gdf, size, CACHE_DIR, log=logger.info)
    return Phase1(cfg, v1_index, gdf, out, journal, logger, device, cache=cache)


# ====================================================================== training
def tier_specs(cfg: Cfg, tier: str) -> list[dict]:
    t = cfg.tiers[tier]
    base = {k: v for k, v in t.items() if k != "models"}
    specs = []
    for m in t.models:
        if isinstance(m, str):
            m = {"name": m, "timm": m}
        s = {**base, **m}
        s.setdefault("name", s["timm"].split(".")[0])
        specs.append(s)
    return specs


def _operating_threshold(spec: dict, yv, pv) -> tuple[float, str]:
    op = spec.get("operating_point", "max_f1")
    if op.startswith("recall@"):
        return M.threshold_at_recall(yv, pv, float(op.split("@")[1])), op
    if op.startswith("precision@"):
        return M.threshold_at_precision(yv, pv, float(op.split("@")[1])), op
    if op == "0.5":
        return 0.5, op
    return M.threshold_max_f1(yv, pv), "max_f1"


_MODEL_LOCK = threading.Lock()  # model creation (global RNG for head init + weight download) one at a time


def _loaders(ctx: Phase1, spec: dict, device, mean, std):
    """GPU-resident pipeline when enabled (default), else the classic CPU DataLoader."""
    cfg = ctx.cfg
    if ctx.cache is not None and device.type == "cuda":
        from ..data.gpu_loader import make_gpu_loaders

        return make_gpu_loaders(ctx.cache_on(device), ctx.gdf, spec["img_size"], mean, std, spec["batch_size"],
                                cfg.get("augment"), seed=cfg.get("seed", 42),
                                balanced=spec.get("balanced_sampler", False),
                                channels_last=cfg.get_path("compute.channels_last", True),
                                eval_batch_mult=cfg.get_path("compute.eval_batch_mult", 2))
    return make_loaders(ctx.gdf, spec["img_size"], mean, std, spec["batch_size"], cfg.get("num_workers", 4),
                        aug=cfg.get("augment"), balanced_sampler=spec.get("balanced_sampler", False),
                        seed=cfg.get("seed", 42))


def run_model(ctx: Phase1, tier: str, spec: dict, pos: str = "", device=None) -> dict:
    """Train + evaluate + plot one candidate on `device`. Efficiency profiling is a separate,
    sequential step (profile_run) so parallel training on the other GPU cannot distort latency."""
    import time

    import torch

    from ..models.classifiers import create_classifier, norm_stats
    from ..train.classifier import predict_proba, train_classifier
    from ..viz.gradcam import gradcam
    from ..viz.live import LiveCurves
    from ..viz.style import PLOT_LOCK

    cfg, log = ctx.cfg, ctx.logger
    device = device or ctx.device
    name = spec["name"]
    mdir = ensure(ctx.out / tier / name)
    rdir = ensure(ctx.journal.root / "models" / tier / name)
    show_keys = set(cfg.get_path("viz.show_per_model", []) or [])
    if (mdir / "metrics.json").exists() and not cfg.get("force", False):
        log.info(f"[{tier}] {name}: cached — loading metrics (set force: true to retrain)")
        return load_json(mdir / "metrics.json")

    t_start = time.perf_counter()
    log.info(f"{'=' * 16} [{tier} {pos}] {name} on {device}  ({spec['timm']}, img {spec['img_size']}, "
             f"batch {spec['batch_size']}) {'=' * 16}")
    with _MODEL_LOCK:
        torch.manual_seed(cfg.get("seed", 42))
        model = create_classifier(spec["timm"], 2, pretrained=spec.get("pretrained", True),
                                  drop_rate=spec.get("drop_rate", 0.2))
    mean, std = norm_stats(model)
    loaders = _loaders(ctx, spec, device, mean, std)
    counts = ctx.gdf[ctx.gdf.split == "train"].label.value_counts().to_dict()
    tcfg = {**cfg.train, **{k: spec[k] for k in ("lr", "epochs", "weight_decay", "freeze_backbone_epochs",
                                                   "monitor", "patience") if k in spec}}
    tcfg.setdefault("progress", cfg.get_path("viz.progress", "auto"))
    tcfg["channels_last"] = cfg.get_path("compute.channels_last", True)
    tcfg["multi_gpu"] = "dataparallel" if cfg.get_path("compute.strategy") == "dataparallel" else None
    live = LiveCurves(f"{tier} {pos} · {name}", enabled=bool(cfg.get_path("viz.live_plot", True)))
    hist = train_classifier(model, loaders, tcfg, mdir, device, log, class_counts=counts, name=name,
                            on_epoch_end=live)
    log.info(f"  [{name}] training done in {(time.perf_counter() - t_start) / 60:.1f} min — evaluating, plotting ...")
    shutil.copy(mdir / "history.csv", rdir / "history.csv")

    model = model.to(device)
    yv, pv, _ = predict_proba(model, loaders["val"], device)
    yt, pt, _ = predict_proba(model, loaders["test"], device)
    thr, op = _operating_threshold(spec, yv, pv)

    val_op, test_op = M.binary_metrics(yv, pv, thr), M.binary_metrics(yt, pt, thr)
    test_05 = M.binary_metrics(yt, pt, 0.5)
    ci_f1 = M.bootstrap_ci(yt, pt, thr, "f1", n=cfg.get_path("eval.bootstrap", 1000))
    ci_rec = M.bootstrap_ci(yt, pt, thr, "recall", n=cfg.get_path("eval.bootstrap", 1000))
    test_df = ctx.gdf[ctx.gdf.split == "test"].reset_index(drop=True)
    val_df = ctx.gdf[ctx.gdf.split == "val"].reset_index(drop=True)
    per_origin = M.per_group_accuracy(yt, pt, test_df.origin.to_numpy(), thr)
    preds = pd.concat([val_df.assign(prob=pv), test_df.assign(prob=pt)])
    preds["pred"] = (preds.prob >= thr).astype(int)
    preds.to_csv(mdir / "predictions.csv", index=False)

    # ---- figures (pyplot is not thread-safe -> one model draws at a time)
    title = f"{tier} · {name}"
    test_ds = GateDataset(test_df)
    with PLOT_LOCK:
        P.plot_history(hist, rdir / "history", title, "history" in show_keys)
        P.plot_confusions({"val": val_op, "test": test_op}, rdir / "confusion", f"{title} — confusion @ {op}",
                          show="confusion" in show_keys)
        P.plot_roc_pr({"val": (yv, pv), "test": (yt, pt)}, rdir / "roc_pr", title, "roc_pr" in show_keys)
        P.plot_calibration_and_scores(yt, pt, thr, rdir / "calibration", title, "calibration" in show_keys)
        wrong = np.where((pt >= thr).astype(int) != yt)[0]
        wrong = wrong[np.argsort(-np.abs(pt[wrong] - thr))]
        P.plot_error_gallery(test_ds, wrong, pt[wrong], rdir / "errors", f"{title} — test errors ({len(wrong)})",
                             "errors" in show_keys)
    try:
        rng = np.random.default_rng(0)
        pick = []
        for _, g in test_df.groupby("origin"):
            pick += list(rng.choice(g.index, min(6, len(g)), replace=False))
        pick = pick[:12]
        tf = build_transforms(spec["img_size"], mean, std, train=False)
        imgs = [test_ds.load_pil(i) for i in pick]
        x = torch.stack([tf(im) for im in imgs]).to(device)
        cams = gradcam(model, x, 1)
        if cams is not None:
            with PLOT_LOCK:
                P.plot_cam_grid(imgs, list(cams), [f"{test_df.origin[i][:16]} p={pt[i]:.2f}" for i in pick],
                                rdir / "gradcam", f"{title} — Grad-CAM for class 'photocard'", "gradcam" in show_keys)
    except Exception as e:  # CAM is a nice-to-have, never fail the run on it
        log.info(f"  [{name}] grad-cam skipped: {e!r}")

    best_row = hist[hist.is_best].iloc[-1]
    summary = {
        "model": name, "tier": tier, "timm": spec["timm"], "img_size": spec["img_size"],
        "epochs_run": int(hist.epoch.max()), "best_epoch": int(best_row.epoch),
        "train_time_s": float(hist.epoch_time_s.sum()), "peak_gpu_mem_gb": float(hist.gpu_mem_gb.max()),
        "operating_point": op, "threshold": thr,
        "val_roc_auc": val_op["roc_auc"], "val_f1": val_op["f1"], "val_recall": val_op["recall"],
        "val_log_loss": val_op["log_loss"],
        **{f"test_{k}": v for k, v in test_op.items() if k not in ("threshold",)},
        "test_f1_ci_lo": ci_f1[0], "test_f1_ci_hi": ci_f1[1],
        "test_recall_ci_lo": ci_rec[0], "test_recall_ci_hi": ci_rec[1],
        "test_f1_at_0.5": test_05["f1"], "test_acc_at_0.5": test_05["accuracy"],
    }
    full = {"summary": summary, "val": val_op, "test": test_op, "test_at_0.5": test_05,
            "test_per_origin": per_origin, "profile": {}, "spec": spec}
    save_json(full, mdir / "metrics.json")
    save_json(full, rdir / "metrics.json")
    log.info(f"  [{name}] -> test@{op}: acc {test_op['accuracy']:.4f} f1 {test_op['f1']:.4f} "
             f"recall {test_op['recall']:.4f} spec {test_op['specificity']:.4f} auc {test_op['roc_auc']:.4f} "
             f"| total {(time.perf_counter() - t_start) / 60:.1f} min")

    del model, loaders
    gc.collect()
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return full


def _eval_sample(ctx: Phase1, spec: dict, mean, std, n: int = 128):
    """Up to n real TEST images as a normalised CPU tensor (for ONNX agreement checks)."""
    import torch
    import torch.nn.functional as F

    if ctx.cache is None:
        return None
    idx = np.where(ctx.gdf.split.to_numpy() == "test")[0][:n]
    x = torch.from_numpy(ctx.cache[idx]).permute(0, 3, 1, 2).float().div_(255)
    s = spec["img_size"]
    if x.shape[-1] != s:
        x = F.interpolate(x, size=(s, s), mode="bilinear", antialias=True, align_corners=False)
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


def profile_run(ctx: Phase1, tier: str, spec: dict) -> dict | None:
    """Efficiency + inference statistics for a trained model, run ALONE after training so numbers are
    not disturbed: params/FLOPs/size, GPU latency+throughput (fp32/fp16, several batch sizes), CPU
    latency/throughput/memory/load time in an isolated process, ONNX fp32/int8, device impact, UX verdict.
    Merged into metrics.json (summary + profile)."""
    import torch

    from ..eval import inference as I
    from ..models.classifiers import count_flops, count_params, create_classifier, norm_stats, state_dict_size_mb

    cfg, log, name = ctx.cfg, ctx.logger, spec["name"]
    icfg = cfg.get("inference", {}) or {}
    mdir, rdir = ctx.out / tier / name, ctx.journal.root / "models" / tier / name
    if not (mdir / "metrics.json").exists():
        return None
    full = load_json(mdir / "metrics.json")
    if full.get("profile", {}).get("inference_version") == INFERENCE_VERSION and not cfg.get("force", False):
        return full
    img = spec["img_size"]
    model = create_classifier(spec["timm"], 2, pretrained=False, drop_rate=0.0)
    model.load_state_dict(torch.load(mdir / "best.pt", map_location="cpu"))
    model.eval()
    mean, std = norm_stats(model)
    prof = {"inference_version": INFERENCE_VERSION, **count_params(model), "size_mb_fp32": state_dict_size_mb(model),
            "gflops": count_flops(model, img), "img_size": img}
    log.info(f"  [{name}] inference benchmarks: GPU ...")
    prof.update(I.gpu_stats(model, img, tuple(icfg.get("gpu_batch_sizes", [1, 8, 32, 64])),
                            runs=int(icfg.get("gpu_runs", 30))))
    log.info(f"  [{name}] inference benchmarks: CPU (isolated process) ...")
    prof.update(I.cpu_stats(spec["timm"], mdir / "best.pt", img, tuple(icfg.get("cpu_threads", [1, 2, 4])),
                            runs=int(icfg.get("cpu_runs", 50))))
    if spec.get("export_onnx", tier == "edge"):
        log.info(f"  [{name}] inference benchmarks: ONNX fp32/int8 ...")
        prof.update(I.onnx_stats(model, img, mdir, name, _eval_sample(ctx, spec, mean, std),
                                 int8=bool(icfg.get("onnx_int8", True))))
    if tier in (icfg.get("device_impact_tiers", ["edge", "server"]) or []):
        log.info(f"  [{name}] device-impact test (simulated user app) ...")
        prof.update(I.device_impact(spec["timm"], mdir / "best.pt", img,
                                    duration=float(icfg.get("impact_duration_s", 4)),
                                    interval_ms=float(icfg.get("impact_interval_ms", 1000))))
    prof.update(I.ux_verdict(prof))
    full["profile"] = prof
    full["summary"].update({k: v for k, v in prof.items() if not isinstance(v, (dict, list))})
    save_json(full, mdir / "metrics.json")
    ensure(rdir)
    save_json(full, rdir / "metrics.json")

    def f(k, fmt="{:.1f}"):
        v = prof.get(k)
        return fmt.format(v) if isinstance(v, (int, float)) and v == v else "–"

    log.info(f"  [{name}] {f('params_M', '{:.2f}')} M params | {f('gflops', '{:.2f}')} GFLOPs | "
             f"GPU bs1 {f('gpu_fp16_bs1_ms', '{:.2f}')} ms, {f('gpu_imgs_per_s', '{:.0f}')} img/s | "
             f"CPU 1t {f('cpu1_median_ms')} ms (p90 {f('cpu1_p90_ms')}), 4t {f('cpu4_median_ms')} ms | "
             f"RAM {f('cpu_infer_rss_mb', '{:.0f}')} MB | load {f('cpu_load_s', '{:.2f}')} s"
             + (f" | ONNX {f('onnx_mb')} MB / int8 {f('onnx_int8_mb')} MB {f('onnx_int8_cpu1_median_ms')} ms"
                if "onnx_mb" in prof else ""))
    if "ux_summary" in prof:
        log.info(f"  [{name}] device impact: user app slowdown {f('impact_user_slowdown_same_core_1hz_pct')}% at 1 img/s "
                 f"(same core), {f('impact_user_slowdown_same_core_cont_pct')}% continuous, "
                 f"{f('impact_user_slowdown_other_core_cont_pct')}% on another core -> {prof['ux_summary']}")
    for k in ("cpu_error", "impact_error", "onnx_error", "onnx_int8_error"):
        if k in prof:
            log.warning(f"  [{name}] {k}: {prof[k]}")
    del model
    gc.collect()
    return full


def _devices(ctx: Phase1) -> list:
    import torch

    if ctx.device.type != "cuda":
        return [ctx.device]
    n = torch.cuda.device_count()
    if ctx.cfg.get_path("compute.strategy", "parallel_models") == "parallel_models" and n > 1:
        return [torch.device(f"cuda:{i}") for i in range(n)]
    return [torch.device("cuda:0")]


def run_tier(ctx: Phase1, tier: str, only: list[str] | None = None) -> pd.DataFrame:
    """Train + evaluate every candidate of a tier, then profile them one by one.

    compute.strategy = parallel_models (default): one worker thread per GPU pulls the next model
    from a queue, so 2×T4 train two models at once. A failing model is logged and skipped.
    """
    import queue
    import time
    import traceback

    specs = [s for s in tier_specs(ctx.cfg, tier) if not only or s["name"] in only]
    devices = _devices(ctx)
    log = ctx.logger
    log.info(f"[{tier}] {len(specs)} candidates on {len(devices)} device(s) {[str(d) for d in devices]}: "
             f"{', '.join(s['name'] for s in specs)}")
    t0 = time.perf_counter()
    todo: queue.Queue = queue.Queue()
    for i, s in enumerate(specs, 1):
        todo.put((i, s))

    def worker(device):
        while True:
            try:
                i, spec = todo.get_nowait()
            except queue.Empty:
                return
            try:
                ctx.results[(tier, spec["name"])] = run_model(ctx, tier, spec, f"{i}/{len(specs)}", device)
            except Exception as e:
                log.error(f"[{tier}] {spec['name']} FAILED: {e!r}\n{traceback.format_exc()}")
                save_json({"error": repr(e), "traceback": traceback.format_exc()},
                          ensure(ctx.out / tier / spec["name"]) / "error.json")

    if len(devices) == 1:
        worker(devices[0])
    else:
        threads = [threading.Thread(target=worker, args=(d,), name=f"train-{d}", daemon=True) for d in devices]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    log.info(f"[{tier}] training finished in {(time.perf_counter() - t0) / 60:.1f} min — profiling efficiency (sequential) ...")

    rows = []
    for spec in specs:
        try:
            full = profile_run(ctx, tier, spec)
            if full:
                rows.append(full["summary"])
        except Exception as e:
            log.error(f"[{tier}] {spec['name']} profiling FAILED: {e!r}\n{traceback.format_exc()}")
            f = ctx.out / tier / spec["name"] / "metrics.json"
            if f.exists():
                rows.append(load_json(f)["summary"])
    log.info(f"[{tier}] done in {(time.perf_counter() - t0) / 60:.1f} min")
    return pd.DataFrame(rows)


# ====================================================================== comparison
def load_tier(ctx: Phase1, tier: str) -> pd.DataFrame:
    rows = []
    for spec in tier_specs(ctx.cfg, tier):
        f = ctx.out / tier / spec["name"] / "metrics.json"
        if f.exists():
            rows.append(load_json(f)["summary"])
    df = pd.DataFrame(rows)
    for c in ("cpu1_median_ms", "cpu4_median_ms", "params_M", "gflops", "size_mb_fp32", "gpu_imgs_per_s"):
        if len(df) and c not in df:
            df[c] = np.nan  # profiling failed / not run: keep the comparison working
    return df


def select_auto(df: pd.DataFrame, sel: dict) -> tuple[str, str]:
    """Pick on VALIDATION metrics only (no test-set selection bias):
    keep models within ``tolerance`` of the best ``metric``; among them take the cheapest
    by ``cost`` (lower is better). Ties broken by val_log_loss."""
    metric, tol, cost = sel.get("metric", "val_roc_auc"), sel.get("tolerance", 0.005), sel.get("cost", "cpu1_median_ms")
    best = df[metric].max()
    pool = df[df[metric] >= best - tol].sort_values([cost, "val_log_loss"], na_position="last")
    pick = pool.iloc[0].model
    why = (f"{metric} within {tol} of best ({best:.4f}): {', '.join(pool.model)}; "
           f"lowest {cost} -> {pick}")
    return pick, why


COMPARE_COLS = ["model", "img_size", "params_M", "gflops", "size_mb_fp32", "cpu1_median_ms", "cpu4_median_ms",
                "gpu_imgs_per_s", "onnx_mb", "epochs_run", "best_epoch", "train_time_s", "peak_gpu_mem_gb", "operating_point", "threshold",
                "val_roc_auc", "val_f1", "val_log_loss", "test_accuracy", "test_balanced_accuracy", "test_precision",
                "test_recall", "test_specificity", "test_f1", "test_f1_ci_lo", "test_f1_ci_hi", "test_mcc",
                "test_roc_auc", "test_pr_auc", "test_ece", "test_brier", "test_fp", "test_fn"]


def compare(ctx: Phase1, tier: str, show: bool = True) -> pd.DataFrame:
    df = load_tier(ctx, tier)
    if df.empty:
        ctx.logger.info(f"[{tier}] nothing trained yet")
        return df
    sel = ctx.cfg.tiers[tier].get("selection", {})
    auto_pick, why = select_auto(df, sel)
    ctx.logger.info(f"[{tier}] auto-selection suggestion: {why}")
    preferred = ctx.cfg.tiers[tier].get("preferred")
    pick = preferred if preferred in set(df.model) else auto_pick  # model highlighted in every figure
    if preferred:
        ctx.logger.info(f"[{tier}] preferred model (config): {preferred}"
                        + ("" if preferred in set(df.model) else " — NOT trained, highlighting auto pick"))
    J, fig = ctx.journal, ctx.journal.root / "figures"
    board = df[[c for c in COMPARE_COLS if c in df]].sort_values(sel.get("metric", "val_roc_auc"), ascending=False)
    J.table(board, f"{tier}_leaderboard")
    inf_cols = ["model"] + [c for c in df.columns if c.startswith(("gpu_", "cpu", "onnx_", "host_")) and
                            not c.endswith(("_error", "_path")) and c != "gpu_name"]
    inf = df[inf_cols]
    J.table(inf.sort_values("cpu1_median_ms", na_position="last") if "cpu1_median_ms" in inf else inf,
            f"{tier}_inference")
    imp_cols = ["model"] + [c for c in df.columns if c.startswith(("impact_", "ux_"))]
    if len(imp_cols) > 1:
        J.table(df[imp_cols].sort_values("model"), f"{tier}_device_impact")

    P.plot_metric_bars(df, ["test_f1", "test_recall", "test_specificity", "test_roc_auc"], fig / f"{tier}_metrics",
                       f"{tier} gate — test metrics @ operating point", highlight=pick, show=show)
    P.plot_metric_bars(df, ["cpu1_median_ms", "params_M", "size_mb_fp32", "train_time_s"], fig / f"{tier}_cost",
                       f"{tier} gate — cost (lower is better)", highlight=pick, show=show)
    P.plot_inference(df, fig / f"{tier}_inference", f"{tier} gate — inference statistics", highlight=pick, show=show)
    P.plot_pareto(df, "cpu1_median_ms", "val_roc_auc", fig / f"{tier}_pareto_latency_valauc",
                  f"{tier}: CPU latency (1 thread) vs val ROC-AUC", highlight=pick, show=show)
    P.plot_pareto(df, "params_M", "test_f1", fig / f"{tier}_pareto_params_testf1",
                  f"{tier}: parameters vs test F1", highlight=pick, show=show)

    hists, curves, origin_rows, preds = {}, {}, {}, {}
    for m in df.model:
        mdir = ctx.out / tier / m
        if (mdir / "history.csv").exists():
            hists[m] = pd.read_csv(mdir / "history.csv")
        if (mdir / "predictions.csv").exists():
            pr = pd.read_csv(mdir / "predictions.csv")
            t = pr[pr.split == "test"]
            curves[m] = (t.label.to_numpy(), t.prob.to_numpy())
            preds[m] = t
        po = load_json(mdir / "metrics.json").get("test_per_origin", {})
        origin_rows[m] = {k: v["accuracy"] for k, v in po.items()}
    if hists:  # every epoch of every model in one table (for the paper's appendix / re-plotting)
        J.table(pd.concat([h.assign(model=m) for m, h in hists.items()], ignore_index=True), f"{tier}_all_histories")
    P.plot_curve_overlay(hists, ["val_loss", "val_roc_auc", "val_f1"], fig / f"{tier}_val_curves",
                         f"{tier} gate — validation curves, all candidates", show=show)
    P.plot_roc_pr(curves, fig / f"{tier}_roc_pr_test", f"{tier} gate — test ROC / PR, all candidates", show=show)
    ot = pd.DataFrame(origin_rows).T
    if not ot.empty:
        J.table(ot.reset_index(names="model"), f"{tier}_test_accuracy_per_class")
        P.plot_group_heatmap(ot, fig / f"{tier}_per_class_accuracy", f"{tier} gate — test accuracy per class",
                             show=show)

    # McNemar: every model vs the highlighted model (preferred, else the auto suggestion)
    if pick in preds:
        ref = preds[pick]
        rows = []
        for m, t in preds.items():
            if m == pick:
                continue
            r = M.mcnemar(ref.label.to_numpy(), ref.pred.to_numpy(), t.pred.to_numpy())
            rows.append({"model_a": pick, "model_b": m, **r})
        if rows:
            mc = pd.DataFrame(rows)
            mc["p_holm"] = M.holm(mc.p_value)  # several models vs one reference -> family-wise correction
            J.table(mc, f"{tier}_mcnemar_vs_{pick}")

    J.json({"suggested": auto_pick, "reason": why, "rule": sel, "preferred": preferred,
            "highlighted": pick}, f"{tier}_auto_selection", "tables")
    J.write_index("Phase 1 — A1/A2 photocard gates")
    if show:
        try:
            from IPython.display import display

            display(board.round(4))
        except Exception:
            pass
    return board


# ====================================================================== finalize
def finalize(ctx: Phase1, edge: str | None = "preferred", server: str | None = "preferred", show: bool = True) -> dict:
    """Freeze the chosen model per tier: a model name, "preferred" (tiers.<tier>.preferred in config,
    falls back to auto) or "auto" (suggestion from compare(), chosen on validation metrics).

    Copies weights/ONNX to outputs/<phase>/final/, the chosen model's figures to
    research/<phase>/final/<tier>/ and writes research/<phase>/selection.json.
    """
    chosen = {}
    for tier, choice in (("edge", edge), ("server", server)):
        if not choice:
            continue
        df = load_tier(ctx, tier)
        if df.empty:
            continue
        pref = ctx.cfg.tiers[tier].get("preferred")
        if choice == "preferred" and pref in set(df.model):
            auto_name, auto_why = select_auto(df, ctx.cfg.tiers[tier].get("selection", {}))
            name, why = pref, f"preferred (config); validation auto-suggestion was {auto_name}: {auto_why}"
        elif choice in ("auto", "preferred"):
            name, why = select_auto(df, ctx.cfg.tiers[tier].get("selection", {}))
        else:
            if choice not in set(df.model):
                raise ValueError(f"{choice!r} not trained for {tier}; available: {list(df.model)}")
            name, why = choice, "manual choice"
        src = ctx.out / tier / name
        fdir = ensure(ctx.out / "final" / tier)
        shutil.copy(src / "best.pt", fdir / f"{name}.pt")
        for onnx in src.glob("*.onnx"):
            shutil.copy(onnx, fdir / onnx.name)
        rsrc = ctx.journal.root / "models" / tier / name
        rdst = ensure(ctx.journal.root / "final" / tier)
        if rdst.exists():
            shutil.rmtree(rdst)  # a previous pick must not leave its figures behind
        shutil.copytree(rsrc, rdst)
        summ = df[df.model == name].iloc[0].to_dict()
        chosen[tier] = {"model": name, "reason": why, "summary": summ}
        ctx.logger.info(f"[{tier}] FINAL = {name} ({why})")
        if show:
            try:
                from IPython.display import Image, Markdown, display

                display(Markdown(f"### {tier.upper()} gate — final model: `{name}`\n\n_{why}_"))
                keys = ["model", "params_M", "gflops", "threshold", "test_accuracy", "test_precision",
                        "test_recall", "test_specificity", "test_f1", "test_roc_auc"]
                display(pd.DataFrame([{k: summ.get(k) for k in keys}]).round(4))
                ikeys = ["cpu1_median_ms", "cpu1_p90_ms", "cpu4_median_ms", "cpu_infer_rss_mb", "cpu_load_s",
                         "gpu_fp16_bs1_ms", "gpu_imgs_per_s", "onnx_mb", "onnx_int8_mb", "onnx_int8_cpu1_median_ms",
                         "impact_user_slowdown_same_core_1hz_pct", "impact_user_slowdown_same_core_cont_pct",
                         "impact_user_slowdown_other_core_cont_pct", "ux_summary"]
                display(pd.DataFrame([{k: summ.get(k) for k in ikeys if k in summ}]).round(3).T.rename(
                    columns={0: "inference"}))
                for fig_name in ("history", "confusion", "roc_pr", "calibration", "gradcam", "errors"):
                    p = figure_file(rdst / fig_name)
                    if p:
                        display(Image(filename=str(p)))
            except ImportError:
                pass
    save_json(chosen, ctx.journal.root / "selection.json")
    if chosen:
        rows = [{"tier": t, **{k: v["summary"].get(k) for k in COMPARE_COLS if k in v["summary"]}} for t, v in chosen.items()]
        ctx.journal.table(pd.DataFrame(rows), "final_models")
    for t in chosen:
        if (ctx.journal.root / "figures").exists():
            ensure(ctx.journal.root / "final" / t / "comparison")
            for fp in (ctx.journal.root / "figures").glob(f"{t}_*"):
                shutil.copy(fp, ctx.journal.root / "final" / t / "comparison" / fp.name)
    ctx.journal.write_index("Phase 1 — A1/A2 photocard gates",
                            "Edge (A1) and server (A2) gates deciding whether an input image is a news photocard. "
                            "See NOTES.md for methodological decisions and caveats; selection.json for the final pick.")
    return chosen


# ====================================================================== download
def package(ctx: Phase1, include_weights: bool = True) -> dict:
    """Zip research/ + outputs/ of this run (results zip + weights zip) and show download links."""
    from ..report.export import package_outputs

    ctx.journal.write_index("Phase 1 — A1/A2 photocard gates")
    return package_outputs(ctx.out.name, include_weights=include_weights)
