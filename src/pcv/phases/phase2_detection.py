"""PHASE 2 — A3: photocard part detection (11 classes) + OCR (Bengali / English).

Notebook flow (each step is one call):

    ctx = p2.prepare(cfg)                    # cleaned v1 boxes, dataset statistics + figures, YOLO export
    p2.run_detectors(ctx)                    # train every detector (one per GPU, live), evaluate, benchmark
    board = p2.compare(ctx)                  # leaderboards, per-class AP, paired bootstrap, Pareto, speed
    p2.finalize(ctx, detector="preferred")   # freeze the detector (config choice | "auto" | a model name)
    p2.run_ocr(ctx)                          # OCR engines on ground-truth TEST crops: speed, agreement, CER
    p2.extract_parts(ctx, ocr="preferred")   # final detector + OCR on every image -> parts for phases 3-4
    files = p2.package(ctx)

All detectors are scored by ONE evaluator (pcv.eval.det_metrics, COCO protocol) on their raw
predictions, so ultralytics and Hugging Face models are compared identically. Per-class confidence
thresholds (max F1 at IoU .5) are chosen on VALIDATION and only applied to TEST.
A model with metrics.json is not retrained (``force: true`` to retrain).
"""
from __future__ import annotations

import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Cfg, save_config
from ..data import detection as DD
from ..data.photocards import CLASS_NAMES
from ..eval import det_metrics as DM
from ..paths import CACHE_DIR, OUTPUT_DIR, REPO_ROOT, RESEARCH_DIR, ensure
from ..report.journal import Journal
from ..train import det_runner as R
from ..train.det_hf import to_pixels
from ..utils import get_logger, load_json, save_json, seed_everything
from ..viz import det_plots as DP
from ..viz import plots as P
from ..viz.style import figure_file

C = len(CLASS_NAMES)
PROFILE_VERSION = 2  # bump to re-run the speed benchmarks of cached models
EVAL_VERSION = 2     # bump to re-evaluate cached models from their saved predictions (no retraining)
TITLE = "Phase 2 — A3 photocard part detection + OCR"

# reduced setting for a pipeline check (15 % of every split, 3 epochs per detector, fewer resamples / timing runs)
QUICK_TEST = {"data.debug_fraction": 0.15, "detectors.debug_epochs": 3, "eval.bootstrap": 100,
              "inference.gpu_runs": 10, "inference.cpu_runs": 3, "ocr.max_crops_per_class": 15}


@dataclass
class Phase2:
    cfg: Cfg
    images: pd.DataFrame
    boxes: pd.DataFrame
    out: Path
    journal: Journal
    logger: object
    data_yaml: Path
    results: dict = field(default_factory=dict)

    @property
    def sizes(self) -> pd.DataFrame:
        return self.images.set_index("image_id")[["width", "height"]]

    def ids(self, split: str) -> list:
        return list(self.images.loc[self.images.split == split, "image_id"])

    def gt(self, split: str | None = None) -> pd.DataFrame:
        b = self.boxes if split is None else self.boxes[self.boxes.split == split]
        return b[["image_id", "split", "cls", "x1", "y1", "x2", "y2"]]


def _show() -> bool:
    try:
        from IPython import get_ipython

        return get_ipython() is not None
    except ImportError:
        return False


def _display(*objs):
    try:
        from IPython.display import display

        for o in objs:
            display(o)
    except ImportError:
        for o in objs:
            print(o)


# ====================================================================== prepare
def prepare(cfg: Cfg) -> Phase2:
    name = cfg.get("phase_name", "phase2_detection")
    debug = bool(cfg.get_path("data.debug_fraction"))
    if debug:
        name += "_debug"
    out = ensure(OUTPUT_DIR / name)
    resumed = None
    if cfg.get("resume_from"):
        src = Path(cfg.resume_from)
        if src.is_dir():
            shutil.copytree(src, out, dirs_exist_ok=True, copy_function=shutil.copyfile)
            rsrc = src.parents[1] / "research" / src.name
            if rsrc.is_dir():
                shutil.copytree(rsrc, RESEARCH_DIR / name, dirs_exist_ok=True, copy_function=shutil.copyfile)
            resumed = src
    log = get_logger("pcv.phase2", out / "run.log")
    if cfg.get("resume_from"):
        log.info(f"resumed from {resumed}" if resumed else f"resume_from {cfg.resume_from} not found — fresh start")
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    J = Journal(RESEARCH_DIR / name)
    J.environment()
    save_config(cfg, J.root / "config_resolved.yaml")
    from ..viz import panels as _panels

    _panels.configure(groups=cfg.get_path("viz.panel_groups", [1, 2, 3, 4]), pdf=cfg.get_path("viz.pdf", True),
                      show_panels=cfg.get_path("viz.show_panels", True))
    show = bool(cfg.get_path("viz.show_dataset", True))

    root = DD.resolve_det_root(cfg.data)
    log.info(f"detection dataset: {root}")
    images, boxes, rep, dropped, dups = DD.build_det_index(cfg.data, root, seed, log.info, CACHE_DIR)
    J.json(rep, "det_dataset_report", "dataset")
    if len(dropped):
        J.table(dropped, "dropped_boxes", "dataset")
    if len(dups):
        J.table(dups, "duplicate_images", "dataset")
    if debug:
        images, boxes = DD.debug_subset(images, boxes, float(cfg.data.debug_fraction), seed)
        log.info(f"DEBUG subset: {len(images)} images, {len(boxes)} boxes "
                 f"({images.split.value_counts().to_dict()})")
    images.to_csv(out / "det_images.csv", index=False)
    boxes.to_csv(out / "det_boxes.csv", index=False)
    J.table(images[["image_id", "split", "is_fake", "source", "width", "height", "n_boxes"]], "det_splits", "dataset")
    ct = DD.class_table(images, boxes)
    J.table(ct, "class_statistics", "dataset")
    co = DD.cooccurrence(boxes)
    J.table(co.reset_index().rename(columns={"index": "class"}), "class_cooccurrence", "dataset")
    log.info("instances per class and split:\n" + ct[["class", "train_instances", "val_instances", "test_instances",
                                                       "train_images", "median_rel_area"]].to_string(index=False))
    rare = ct[ct.test_instances < int(cfg.get_path("eval.rare_min_gt", 20))]["class"].tolist()
    if rare:
        log.warning(f"classes with < {cfg.get_path('eval.rare_min_gt', 20)} TEST instances (AP is unreliable, "
                    f"reported with counts; mAP_common excludes them): {rare}")

    DP.plot_det_dataset(images, boxes, co, J.path("dataset", "det_dataset"), show)
    DP.plot_center_heatmaps(boxes, J.path("dataset", "box_centres"), show=False)
    rng = np.random.default_rng(0)
    tr = images[images.split == "train"]
    n = min(int(cfg.get_path("viz.samples", 6)), len(tr))
    DP.plot_gt_samples(images, boxes, list(tr.image_id.iloc[sorted(rng.choice(len(tr), n, replace=False))]),
                       J.path("dataset", "gt_samples"), "Ground-truth annotations (train)", show)
    DP.plot_class_crops(images, boxes, J.path("dataset", "class_examples"), per_class=4, show=False)

    try:
        ct_md = ct[["class", "train_instances", "val_instances", "test_instances", "n_small", "n_medium", "n_large"]
                   ].to_markdown(index=False)
    except ImportError:
        ct_md = ct.to_string(index=False)
    J.note("Detection dataset and cleaning",
           f"Source: classification-detection-dataset-v1 ({rep['n_images_raw']} images, 11 part classes, YOLO labels), "
           f"its own train/val/test split is kept. Box cleaning: {rep['box_degenerate']} degenerate boxes "
           f"(< {rep['min_box_px']} px wide or high, e.g. zero-area labels) and {rep['box_duplicate']} duplicate boxes "
           f"(same class, IoU > {rep['dup_iou']}) dropped, {rep['box_clipped']} boxes clipped to the image "
           f"(dataset/dropped_boxes.csv). Image duplicates (MD5): {rep['duplicates_within_split_removed']} within a split "
           f"removed, {rep['duplicates_cross_split']} across splits ({rep['cross_split_policy']}: a later-split copy of an "
           f"earlier-split image is removed so test never contains a training image; dataset/duplicate_images.csv). "
           f"{rep['exif_rotated_images']} images carry an EXIF rotation.\n\n{ct_md}")
    J.note("Evaluation protocol",
           "One evaluator for every backend (pcv/eval/det_metrics.py, COCO protocol re-implemented in numpy): "
           "predictions at confidence >= 0.001, top 100 per image and class, greedy matching to the best unmatched "
           "ground truth, AP = mean interpolated precision at 101 recall points, mAP50:95 = mean over IoU .50:.05:.95 "
           "and over classes with ground truth. AP by size uses COCO pixel-area buckets (small < 32², medium < 96²). "
           "Boxes are compared in pixels. Per-class confidence thresholds maximise F1 at IoU .5 on VALIDATION and are "
           "applied unchanged to TEST (precision / recall / F1 / confusion matrix). 95% CIs: image-level bootstrap; "
           "model differences: paired bootstrap on the same resampled images. Model selection uses validation only. "
           f"PRIMARY metric: mAP_common = mAP50:95 over a FIXED class set, the classes with >= "
           f"{cfg.get_path('eval.rare_min_gt', 20)} instances in both validation and test. Reason: with all 11 classes, a "
           "class with 1-2 test boxes (source_logo) weighs 1/11 of the score, so one box moves mAP by up to 0.09, and "
           "in bootstrap resamples the class drops in and out (the mean is over classes present), which skews the "
           "all-class CI and paired tests. mAP over all classes is still reported next to it.")
    data_yaml = DD.export_yolo(images, boxes, CACHE_DIR / name / "yolo")
    log.info(f"YOLO dataset: {data_yaml}")
    return Phase2(cfg, images, boxes, out, J, log, data_yaml)


# ====================================================================== specs
def det_specs(cfg: Cfg) -> list[dict]:
    d = cfg.detectors
    base = {k: v for k, v in d.items() if k not in ("models", "preferred", "selection")}
    debug = bool(cfg.get_path("data.debug_fraction"))
    specs = []
    for m in d.models:
        s = {**base, **m}
        for k in ("args", "augment"):
            if isinstance(base.get(k), dict) or isinstance(m.get(k), dict):
                s[k] = {**(base.get(k) or {}), **(m.get(k) or {})}
        s.setdefault("backend", "ultralytics")
        if debug:
            s["epochs"] = min(int(s["epochs"]), int(d.get("debug_epochs", 3)))
        specs.append(s)
    return specs


def _mdir(ctx: Phase2, name: str) -> Path:
    return ctx.out / "models" / name


def _slots(ctx: Phase2) -> list:
    try:
        import torch

        n = torch.cuda.device_count()
    except ImportError:
        n = 0
    if n == 0:
        ctx.logger.warning("no GPU: detectors will train on CPU (very slow)")
        return [""]
    if ctx.cfg.get_path("compute.strategy", "parallel_models") == "parallel_models":
        return [str(i) for i in range(n)]
    return ["0"]


# ====================================================================== training
def run_detectors(ctx: Phase2, only: list[str] | None = None) -> pd.DataFrame:
    """Train (one subprocess per GPU, live epoch lines + chart), evaluate, then benchmark sequentially."""
    cfg, log = ctx.cfg, ctx.logger
    specs = [s for s in det_specs(cfg) if not only or s["name"] in only]
    force = bool(cfg.get("force", False))

    def stale(s):
        f = _mdir(ctx, s["name"]) / "metrics.json"
        return not f.exists() or load_json(f).get("summary", {}).get("eval_version") != EVAL_VERSION

    todo = [s for s in specs if force or stale(s)]
    for s in list(todo):  # trained earlier, evaluation missing / outdated / interrupted -> evaluate only
        md = _mdir(ctx, s["name"])
        if not force and (md / "train.result.json").exists() and (md / "pred_test.csv").exists():
            try:
                log.info(f"[{s['name']}] trained earlier — evaluating only (evaluation protocol v{EVAL_VERSION})")
                ctx.results[s["name"]] = evaluate_model(ctx, s, load_json(md / "train.result.json"))
                todo.remove(s)
            except Exception as e:  # noqa: BLE001
                log.warning(f"[{s['name']}] re-evaluation failed ({e!r}) — retraining")
    for s in specs:
        if s not in todo:
            log.info(f"[{s['name']}] cached (metrics.json exists) — skipped; set force: true to retrain")
    slots = _slots(ctx)
    jobs = []
    for s in todo:
        md = ensure(_mdir(ctx, s["name"]))
        (md / "history.csv").unlink(missing_ok=True)
        jobs.append({"mode": "train", "job_name": "train", "spec": s, "out_dir": str(md), "data_yaml": str(ctx.data_yaml),
                     "images_csv": str(ctx.out / "det_images.csv"), "boxes_csv": str(ctx.out / "det_boxes.csv"),
                     "seed": int(cfg.get("seed", 42)), "workers": int(cfg.get_path("compute.workers_per_job", 2)),
                     "cache": cfg.get_path("compute.ultralytics_cache", "ram"), "predict_splits": ["val", "test"]})
    if jobs:
        log.info(f"training {len(jobs)} detector(s) on slot(s) {slots}: {', '.join(j['spec']['name'] for j in jobs)}")
    from ..viz.live import LiveMulti

    live = LiveMulti("Detectors — live validation curves", [("val_map", "val mAP50:95"), ("val_map50", "val mAP50"),
                                                             ("train_loss", "train loss")],
                     enabled=bool(cfg.get_path("viz.live_plot", True)) and bool(jobs))
    hist: dict = {}
    t0 = time.time()

    def on_event(job, ev):
        name, kind = ev.get("model"), ev.get("kind")
        if kind == "epoch":
            f = lambda k, p=4: f"{ev[k]:.{p}f}" if isinstance(ev.get(k), (int, float)) and ev[k] == ev[k] else "–"  # noqa: E731
            log.info(f"[{name}] epoch {ev['epoch']}/{ev['epochs']} | train loss {f('train_loss')} val loss {f('val_loss')} "
                     f"| val mAP50 {f('val_map50')} mAP50:95 {f('val_map')} P {f('val_precision', 3)} R {f('val_recall', 3)} "
                     f"| {f('epoch_time_s', 0)}s{'  * best' if ev.get('best') else ''}")
            hp = Path(job["out_dir"]) / "history.csv"
            if hp.exists():
                try:
                    hist[name] = pd.read_csv(hp)
                    live.update(hist)
                except Exception:
                    pass
        elif kind == "log":
            log.info(f"[{name}] {ev.get('msg')}")
        elif kind == "failed":
            log.error(f"[{name}] {ev.get('mode')} FAILED: {ev.get('error')}")

    def on_finish(job, rc):
        name = job["spec"]["name"]
        res = R.result(job)
        if rc != 0 or res is None:
            log.error(f"[{name}] training failed (exit {rc}). Last log lines:\n{R.tail(Path(job['out_dir']) / 'train.log')}")
            return
        log.info(f"[{name}] trained in {res['train_time_s'] / 60:.1f} min — evaluating ...")
        try:
            ctx.results[name] = evaluate_model(ctx, job["spec"], res)
        except Exception as e:  # noqa: BLE001
            log.error(f"[{name}] evaluation FAILED: {e!r}\n{traceback.format_exc()}")
            save_json({"error": repr(e), "traceback": traceback.format_exc()}, Path(job["out_dir"]) / "eval.error.json")

    if jobs:
        R.run_jobs(jobs, slots, on_event, on_finish, poll=float(cfg.get_path("compute.poll_s", 3)))
        log.info(f"training finished in {(time.time() - t0) / 60:.1f} min — speed benchmarks (one model at a time) ...")
    for s in specs:
        if (_mdir(ctx, s["name"]) / "metrics.json").exists():
            try:
                profile_model(ctx, s)
            except Exception as e:  # noqa: BLE001
                log.error(f"[{s['name']}] benchmark FAILED: {e!r}\n{traceback.format_exc()}")
    return load_board(ctx)


# ====================================================================== evaluation
def _thr_from_json(d: dict) -> dict[int, float]:
    return {CLASS_NAMES.index(k) if k in CLASS_NAMES else int(k): float(v) for k, v in d.items()}


def _preds(ctx: Phase2, name: str, split: str) -> pd.DataFrame:
    p = _mdir(ctx, name) / f"pred_{split}.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["image_id", "cls", "score", "x1", "y1", "x2", "y2"])
    return to_pixels(df, ctx.sizes)


def _common(ctx: Phase2) -> np.ndarray:
    """Classes with >= eval.rare_min_gt instances in BOTH validation and test: one fixed class set for
    mAP_common on every split, model and bootstrap resample."""
    k = int(ctx.cfg.get_path("eval.rare_min_gt", 20))
    n = lambda s: ctx.gt(s).cls.value_counts().reindex(range(C), fill_value=0).to_numpy()  # noqa: E731
    return (n("val") >= k) & (n("test") >= k)


def _eval_split(ctx: Phase2, pred: pd.DataFrame, split: str, thr: dict | None):
    gt, ids = ctx.gt(split), ctx.ids(split)
    m = DM.match(gt, pred, ids, C)
    if thr is None:
        thr = DM.best_f1_thresholds(m)
    by_area = {a: DM.match(gt, pred, ids, C, area=a) for a in ("small", "medium", "large")}
    ev = DM.evaluate(m, CLASS_NAMES, thr, by_area, int(ctx.cfg.get_path("eval.rare_min_gt", 20)), common=_common(ctx))
    return m, thr, ev


def evaluate_model(ctx: Phase2, spec: dict, train_res: dict | None = None, show: bool | None = None) -> dict:
    """Shared-protocol evaluation of a trained detector + every per-model figure and table."""
    cfg, log = ctx.cfg, ctx.logger
    name = spec["name"]
    md, rd = _mdir(ctx, name), ensure(ctx.journal.root / "models" / name)
    show = bool(cfg.get_path("viz.show_per_model", False)) if show is None else show
    pv, pt = _preds(ctx, name, "val"), _preds(ctx, name, "test")
    m_val, thr, ev_val = _eval_split(ctx, pv, "val", None)
    m_test, _, ev_test = _eval_split(ctx, pt, "test", thr)
    B = int(cfg.get_path("eval.bootstrap", 500))
    bs = DM.bootstrap({name: m_test}, B, seed=0, common=_common(ctx))[name]
    cm = DM.confusion(ctx.gt("test"), pt, ctx.ids("test"), C, thr)
    hist = pd.read_csv(md / "history.csv") if (md / "history.csv").exists() else pd.DataFrame()
    prev = load_json(md / "metrics.json") if (md / "metrics.json").exists() else {}
    s = {"model": name, "backend": spec.get("backend", "ultralytics"), "arch": spec.get("arch") or spec.get("weights"),
         "img_size": int(spec.get("img_size", 640)), "epochs_cfg": int(spec["epochs"]), "epochs_run": int(len(hist)),
         "best_epoch": int(hist.loc[hist.is_best.astype(bool), "epoch"].max()) if len(hist) and hist.is_best.astype(bool).any() else None,
         "train_time_s": (train_res or {}).get("train_time_s", prev.get("summary", {}).get("train_time_s")),
         **{f"val_{k}": v for k, v in ev_val["summary"].items()},
         **{f"test_{k}": v for k, v in ev_test["summary"].items()}}
    s["test_map_ci_lo"], s["test_map_ci_hi"] = DM.ci(bs["map"])
    s["test_map50_ci_lo"], s["test_map50_ci_hi"] = DM.ci(bs["map50"])
    s["test_map_common_ci_lo"], s["test_map_common_ci_hi"] = DM.ci(bs["map_common"])
    s["eval_version"] = EVAL_VERSION
    for c, n in enumerate(CLASS_NAMES):
        s[f"test_ap_{n}"] = ev_test["per_class"].ap.iat[c]
        s[f"val_ap_{n}"] = ev_val["per_class"].ap.iat[c]
        lo, hi = DM.ci(bs["ap_class"][:, c])
        s[f"test_ap_{n}_ci_lo"], s[f"test_ap_{n}_ci_hi"] = lo, hi
    if prev.get("profile"):
        s.update({k: v for k, v in prev["profile"].items() if not isinstance(v, (dict, list))})
    pc = ev_val["per_class"].add_prefix("val_").rename(columns={"val_class": "class"}).merge(
        ev_test["per_class"].add_prefix("test_").rename(columns={"test_class": "class"}), on="class")
    full = {"summary": s, "thresholds": {CLASS_NAMES[c]: t for c, t in thr.items()},
            "per_class_val": ev_val["per_class"].to_dict("records"), "per_class_test": ev_test["per_class"].to_dict("records"),
            "confusion_test": cm.tolist(), "profile": prev.get("profile", {}), "spec": spec,
            "common_classes": [n for n, c in zip(CLASS_NAMES, _common(ctx)) if c]}
    save_json(full, md / "metrics.json")
    save_json(full, rd / "metrics.json")
    ctx.journal.table(pc, "per_class", f"models/{name}")
    if len(hist):
        hist.to_csv(rd / "history.csv", index=False)

    title = f"{name}"
    if len(hist):
        DP.plot_det_history(hist, rd / "history", f"{title} — training history", show)
    DP.plot_per_class(ev_val["per_class"], ev_test["per_class"], rd / "per_class", f"{title} — per-class AP", show=False)
    DP.plot_pr_curves(m_test, rd / "pr_curves", f"{title} — precision-recall (test)")
    DP.plot_conf_curves(m_val, thr, rd / "confidence_curves", f"{title} — confidence threshold choice (validation)")
    DP.plot_det_confusion(cm, rd / "confusion", f"{title} — confusion matrix at the val-chosen thresholds (test)")
    DP.plot_ap_by_size(ev_test["per_class"], rd / "ap_by_size", f"{title} — AP by object size (test)")
    op = pt[pt.score.to_numpy() >= pt.cls.map(lambda c: thr.get(int(c), 0.25)).to_numpy()] if len(pt) else pt
    errs = DM.per_image_errors(m_test, thr).sort_values(["f1", "fn"], ascending=[True, False])
    errs.to_csv(rd / "per_image_errors.csv", index=False)
    rng = np.random.default_rng(0)
    test_ids = ctx.ids("test")
    k = int(cfg.get_path("viz.gallery", 4))
    rand = [test_ids[i] for i in sorted(rng.choice(len(test_ids), min(k, len(test_ids)), replace=False))]
    ei = errs.set_index("image_id")
    cap = lambda i: f"F1 {ei.at[i, 'f1']:.2f} · FP {ei.at[i, 'fp']} · FN {ei.at[i, 'fn']}"  # noqa: E731
    DP.plot_pred_gallery(ctx.images, ctx.gt("test"), op, rand, [cap(i) for i in rand], rd / "gallery_random",
                         f"{title} — random test images (left: ground truth, right: prediction)")
    worst = list(errs.image_id.head(k))
    DP.plot_pred_gallery(ctx.images, ctx.gt("test"), op, worst, [cap(i) for i in worst], rd / "gallery_worst",
                         f"{title} — hardest test images (lowest F1)")
    log.info(f"[{name}] val mAP50:95 {s['val_map']:.4f} (common {s['val_map_common']:.4f}) | TEST mAP50:95 "
             f"{s['test_map']:.4f}, common {s['test_map_common']:.4f} [{s['test_map_common_ci_lo']:.4f}, "
             f"{s['test_map_common_ci_hi']:.4f}] mAP50 {s['test_map50']:.4f} "
             f"P {s['test_precision']:.3f} R {s['test_recall']:.3f} F1 {s['test_f1']:.3f}")
    return full


# ====================================================================== speed benchmarks
def profile_model(ctx: Phase2, spec: dict) -> dict:
    cfg, log, name = ctx.cfg, ctx.logger, spec["name"]
    md = _mdir(ctx, name)
    full = load_json(md / "metrics.json")
    if full.get("profile", {}).get("profile_version") == PROFILE_VERSION and not cfg.get("force", False):
        return full
    icfg = cfg.get("inference", {}) or {}
    from ..models.detectors import best_weights

    w = best_weights(spec, md)
    test = ctx.images[ctx.images.split == "test"]
    paths = list(test.path.iloc[:int(icfg.get("n_images", 20))])
    prof: dict = {"profile_version": PROFILE_VERSION}
    base = {"spec": spec, "weights": str(w), "paths": paths, "out_dir": str(md)}
    if _slots(ctx) != [""]:
        log.info(f"  [{name}] GPU end-to-end latency / throughput ...")
        job = {**base, "mode": "gpu", "job_name": "profile_gpu", "runs": int(icfg.get("gpu_runs", 50))}
        R.run_jobs([job], ["0"], poll=1.0)
        r = R.result(job)
        prof.update(r or {"gpu_error": (R.error(job) or {}).get("error", "unknown")})
    for i, t in enumerate(icfg.get("cpu_threads", []) or []):
        log.info(f"  [{name}] CPU end-to-end latency, {t} thread(s) ...")
        job = {**base, "mode": "cpu", "job_name": f"profile_cpu{t}", "threads": int(t), "runs": int(icfg.get("cpu_runs", 15)),
               "flops": i == 0}
        R.run_jobs([job], [""], poll=1.0, extra_env={"OMP_NUM_THREADS": str(t), "MKL_NUM_THREADS": str(t)})
        r = R.result(job)
        prof.update(r or {f"cpu{t}_error": (R.error(job) or {}).get("error", "unknown")})
    full["profile"] = prof
    full["summary"].update({k: v for k, v in prof.items() if not isinstance(v, (dict, list))})
    save_json(full, md / "metrics.json")
    save_json(full, ensure(ctx.journal.root / "models" / name) / "metrics.json")

    def f(k, fmt="{:.1f}"):
        v = prof.get(k)
        return fmt.format(v) if isinstance(v, (int, float)) and v == v else "–"

    cpu = "".join(f" | CPU {t} thread(s) {f(f'cpu{t}_e2e_median_ms', '{:.0f}')} ms" for t in icfg.get("cpu_threads", []) or [])
    log.info(f"  [{name}] {f('params_M', '{:.1f}')} M params, {f('gflops', '{:.0f}')} GFLOPs | GPU 1 img fp16 "
             f"{f('gpu_fp16_e2e_median_ms')} ms / fp32 {f('gpu_fp32_e2e_median_ms')} ms, batch-16 "
             f"{f('gpu_fp16_bs16_imgs_s', '{:.0f}')} img/s, {f('gpu_fp16_mem_mb', '{:.0f}')} MB | load "
             f"{f('gpu_load_s', '{:.2f}')} s{cpu}")
    for k in [k for k in prof if k.endswith("_error")]:
        log.warning(f"  [{name}] {k}: {prof[k]}")
    return full


# ====================================================================== comparison
BOARD_COLS = ["model", "backend", "img_size", "params_M", "gflops", "size_mb", "val_map_common", "val_map", "val_map50",
              "test_map_common", "test_map_common_ci_lo", "test_map_common_ci_hi", "test_map50_common", "test_map",
              "test_map_ci_lo", "test_map_ci_hi", "test_map50", "test_map75", "test_map_medium", "test_map_large",
              "test_precision", "test_recall", "test_f1", "test_macro_f1",
              "test_mean_iou_tp50", "gpu_fp16_e2e_median_ms", "gpu_fp32_e2e_median_ms", "gpu_fp16_bs16_imgs_s",
              "gpu_fp16_mem_mb", "gpu_load_s", "cpu1_e2e_median_ms", "cpu4_e2e_median_ms", "train_time_s", "epochs_run",
              "best_epoch"]


def load_board(ctx: Phase2) -> pd.DataFrame:
    rows = []
    for s in det_specs(ctx.cfg):
        f = _mdir(ctx, s["name"]) / "metrics.json"
        if f.exists():
            rows.append(load_json(f)["summary"])
    return pd.DataFrame(rows)


def select_auto(df: pd.DataFrame, sel: dict) -> tuple[str, str]:
    """VALIDATION only: models within `tolerance` of the best `metric`, then the cheapest by `cost`."""
    metric, tol, cost = sel.get("metric", "val_map_common"), float(sel.get("tolerance", 0.01)), sel.get("cost", "gpu_fp16_e2e_median_ms")
    if metric not in df:
        metric = "val_map"
    best = df[metric].max()
    pool = df[df[metric] >= best - tol].copy()
    if cost not in pool:
        pool[cost] = np.nan
    pool = pool.sort_values([cost, metric], ascending=[True, False], na_position="last")
    pick = str(pool.iloc[0].model)
    return pick, f"{metric} within {tol} of best ({best:.4f}): {', '.join(pool.model)}; lowest {cost} -> {pick}"


def _highlight(ctx: Phase2, df: pd.DataFrame) -> tuple[str, str, str]:
    auto, why = select_auto(df, ctx.cfg.get_path("detectors.selection", {}) or {})
    pref = ctx.cfg.get_path("detectors.preferred")
    return (pref if pref in set(df.model) else auto), auto, why


def compare(ctx: Phase2, show: bool = True) -> pd.DataFrame:
    df = load_board(ctx)
    if df.empty:
        ctx.logger.info("no detector evaluated yet")
        return df
    log, J = ctx.logger, ctx.journal
    fig = J.root / "figures"
    pick, auto, why = _highlight(ctx, df)
    log.info(f"auto-selection suggestion: {why}")
    key = "val_map_common" if "val_map_common" in df else "val_map"
    board = df[[c for c in BOARD_COLS if c in df]].sort_values(key, ascending=False)
    J.table(board, "detector_leaderboard")
    for split in ("test", "val"):
        t = df.set_index("model")[[f"{split}_ap_{n}" for n in CLASS_NAMES]]
        t.columns = list(CLASS_NAMES)
        J.table(t.reset_index(), f"per_class_ap_{split}")
    J.table(df.set_index("model")[[f"test_ap_{n}" for n in CLASS_NAMES] + [f"test_ap_{n}_ci_{b}" for n in CLASS_NAMES
                                                                          for b in ("lo", "hi")]].reset_index(),
            "per_class_ap_test_ci")
    inf_cols = ["model"] + [c for c in df.columns if c.startswith(("gpu_", "cpu")) or c in ("params_M", "gflops", "size_mb")]
    J.table(df[[c for c in dict.fromkeys(inf_cols) if c in df]], "detector_inference")

    P.plot_metric_bars(df, ["val_map_common", "test_map_common", "test_map", "test_map50", "test_map75", "test_f1"],
                       fig / "detector_metrics", "Detectors — accuracy", highlight=pick, show=show)
    t = df.set_index("model")[[f"test_ap_{n}" for n in CLASS_NAMES]]
    t.columns = list(CLASS_NAMES)
    DP.plot_class_heatmap(t, fig / "detector_per_class_ap", "Test AP50:95 per class and detector", show=show)
    for x, label in (("gpu_fp16_e2e_median_ms", "gpu"), ("cpu1_e2e_median_ms", "cpu1")):
        if x in df and df[x].notna().any():
            P.plot_pareto(df, x, key, fig / f"detector_pareto_{label}", f"Detectors: {x} vs validation {key}",
                          highlight=pick, show=show)
    hists = {}
    for n in df.model:
        hp = _mdir(ctx, n) / "history.csv"
        if hp.exists():
            hists[n] = pd.read_csv(hp)
    if hists:
        P.plot_curve_overlay(hists, ["val_map", "val_map50", "train_loss", "val_loss"], fig / "detector_curves",
                             "Detectors — training curves (validation)", show=False)
    DP.plot_det_inference(df, fig / "detector_inference", "Detectors — speed and size", highlight=pick, show=show)

    # paired bootstrap of test mAP differences vs the highlighted model (same resampled images for every model)
    ms = {n: DM.match(ctx.gt("test"), _preds(ctx, n, "test"), ctx.ids("test"), C) for n in df.model}
    B = int(ctx.cfg.get_path("eval.bootstrap", 500))
    bs = DM.bootstrap(ms, B, seed=1, common=_common(ctx))
    rows = []
    for metric, col in (("map_common", "test_map_common"), ("map", "test_map")):
        ref = bs[pick][metric]
        for n in df.model:
            d = bs[n][metric] - ref
            point = float(df.loc[df.model == n, col].iat[0] - df.loc[df.model == pick, col].iat[0])
            lo, hi = DM.ci(d)
            nb = int(np.isfinite(d).sum())  # two-sided bootstrap p with the +1 correction (never exactly 0)
            p = float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (nb + 1))) if n != pick else 1.0
            rows.append({"metric": col, "model": n, "reference": pick, "diff": point, "lo": lo, "hi": hi, "p_two_sided": p})
    paired = pd.DataFrame(rows)
    from ..eval.metrics import holm

    paired["p_holm"] = np.nan
    for metric, g in paired[paired.model != pick].groupby("metric"):
        paired.loc[g.index, "p_holm"] = holm(g.p_two_sided)
    J.table(paired, "detector_paired_bootstrap")
    pc_ = paired[(paired.metric == "test_map_common") & (paired.model != pick)]
    if len(pc_):
        DP.plot_forest(pc_, fig / "detector_paired_bootstrap",
                       f"Test mAP50:95 (common classes) difference vs {pick} (paired bootstrap, {B} resamples)", show=show)
    J.json({"suggested": auto, "reason": why, "rule": dict(ctx.cfg.get_path("detectors.selection", {}) or {}),
            "preferred": ctx.cfg.get_path("detectors.preferred"), "highlighted": pick}, "detector_auto_selection", "tables")
    if show:
        _display(board.round(4))
    return board


# ====================================================================== final choice
def finalize(ctx: Phase2, detector: str = "preferred", show: bool = True) -> dict:
    """Freeze the detector: a model name, "preferred" (detectors.preferred, falls back to auto) or "auto"."""
    df = load_board(ctx)
    if df.empty:
        raise RuntimeError("no evaluated detector — run run_detectors first")
    auto, why_auto = select_auto(df, ctx.cfg.get_path("detectors.selection", {}) or {})
    pref = ctx.cfg.get_path("detectors.preferred")
    if detector == "preferred" and pref in set(df.model):
        name, why = pref, f"preferred (config); validation auto-suggestion was {auto}: {why_auto}"
    elif detector in ("auto", "preferred"):
        name, why = auto, why_auto
    else:
        if detector not in set(df.model):
            raise ValueError(f"{detector!r} not evaluated; available: {list(df.model)}")
        name, why = detector, "manual choice"
    spec = next(s for s in det_specs(ctx.cfg) if s["name"] == name)
    from ..models.detectors import best_weights

    src = best_weights(spec, _mdir(ctx, name))
    fdir = ensure(ctx.out / "final" / "detector")
    for old in fdir.iterdir():
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    (shutil.copytree if src.is_dir() else shutil.copy)(src, fdir / src.name)
    full = load_json(_mdir(ctx, name) / "metrics.json")
    sel = {"detector": name, "reason": why, "spec": spec, "weights": f"final/detector/{src.name}",
           "thresholds": full["thresholds"], "summary": full["summary"]}
    save_json(sel, fdir / "selection.json")
    rdst = ctx.journal.root / "final" / "detector"
    if rdst.exists():
        shutil.rmtree(rdst)
    shutil.copytree(ctx.journal.root / "models" / name, rdst)
    ensure(rdst / "comparison")
    for fp in (ctx.journal.root / "figures").glob("detector_*"):
        if fp.is_file():
            shutil.copy(fp, rdst / "comparison" / fp.name)
    prev = load_json(ctx.journal.root / "selection.json") if (ctx.journal.root / "selection.json").exists() else {}
    prev["detector"] = {k: v for k, v in sel.items() if k != "spec"}
    save_json(prev, ctx.journal.root / "selection.json")
    ctx.logger.info(f"FINAL detector = {name} ({why})")
    if show:
        try:
            from IPython.display import Image, Markdown

            s = full["summary"]
            _display(Markdown(f"### Final detector: `{name}`\n\n_{why}_"))
            keys = ["model", "img_size", "params_M", "gflops", "val_map_common", "test_map_common", "test_map_common_ci_lo",
                    "test_map_common_ci_hi", "val_map", "test_map", "test_map50", "test_precision", "test_recall", "test_f1",
                    "gpu_fp16_e2e_median_ms", "gpu_fp32_e2e_median_ms", "gpu_fp16_bs16_imgs_s", "cpu1_e2e_median_ms", "cpu4_e2e_median_ms"]
            _display(pd.DataFrame([{k: s[k] for k in keys if s.get(k) is not None}]).round(4).T.rename(columns={0: name}))
            for f in ("per_class", "history", "confusion", "gallery_random"):
                p = figure_file(rdst / f)
                if p:
                    _display(Image(filename=str(p)))
        except ImportError:
            pass
    ctx.journal.write_index(TITLE)
    return sel


def _final(ctx: Phase2) -> dict:
    p = ctx.out / "final" / "detector" / "selection.json"
    if not p.exists():
        raise RuntimeError("no final detector — run finalize(ctx, ...) first")
    return load_json(p)


# ====================================================================== OCR comparison
def _crop(im, x1, y1, x2, y2, pad: float):
    W, H = im.size
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return im.crop((max(0, int(x1 - pw)), max(0, int(y1 - ph)), min(W, int(np.ceil(x2 + pw))), min(H, int(np.ceil(y2 + ph)))))


def gt_crops(ctx: Phase2, split: str, classes: list[str], pad: float = 0.04, max_per_class: int | None = None,
             seed: int = 0) -> list[dict]:
    """Ground-truth part crops of one split (isolates OCR quality from detection errors)."""
    from concurrent.futures import ThreadPoolExecutor

    b = ctx.boxes[(ctx.boxes.split == split) & ctx.boxes.name.isin(classes)].copy()
    b["k"] = b.groupby("image_id").cumcount()
    if max_per_class:
        b = b.sample(frac=1.0, random_state=seed).groupby("name").head(int(max_per_class))
    paths = ctx.images.set_index("image_id").path

    def one(item):
        iid, g = item
        im = DD.load_rgb(paths[iid])
        return [{"crop_id": f"{Path(iid).stem}__{r.k:02d}_{r.name}", "image_id": iid, "cls_name": r.name,
                 "image": _crop(im, r.x1, r.y1, r.x2, r.y2, pad)} for r in g.itertuples(index=False)]

    with ThreadPoolExecutor(8) as ex:
        out = [c for lst in ex.map(one, list(b.groupby("image_id"))) for c in lst]
    return sorted(out, key=lambda c: c["crop_id"])


def _engine_cfgs(ocfg: dict, engines) -> list[tuple[str, dict]]:
    out = []
    for e in engines or ocfg.get("engines", ["easyocr"]):
        if isinstance(e, dict):
            out.append((e["name"], e))
        else:
            out.append((e, dict((ocfg.get("engine_args", {}) or {}).get(e, {}) or {})))
    return out


def _run_engine(ctx: Phase2, ename: str, ecfg: dict, crops: list[dict]):
    import os

    from ..eval import ocr as O
    from ..train.classifier import progress

    t = time.time()
    eng = O.make_engine(ename, ecfg)
    ctx.logger.info(f"[ocr] {ename}: loaded in {time.time() - t:.1f}s, reading {len(crops)} crops ...")
    cpu_engine = str(ecfg.get("kind", ename)).startswith("tesseract")  # GPU engines run one crop at a time
    workers = int(ctx.cfg.get_path("ocr.cpu_workers", os.cpu_count() or 2)) if cpu_engine else 1
    mode = ctx.cfg.get_path("viz.progress", "auto")
    df = O.run_engine(eng, crops, workers, progress=lambda it: progress(it, f"ocr {ename}", len(crops), mode, leave=True))
    del eng
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
    return df


def run_ocr(ctx: Phase2, engines: list | None = None, show: bool = True) -> pd.DataFrame:
    """Compare OCR engines on ground-truth crops of the comparison split (default: test)."""
    from ..eval import ocr as O

    cfg, log, J = ctx.cfg, ctx.logger, ctx.journal
    ocfg = cfg.get("ocr", {}) or {}
    split = ocfg.get("compare_split", "test")
    classes = list(ocfg.get("classes", ["source", "title", "text", "date", "url", "ad", "speaker"]))
    crops = gt_crops(ctx, split, classes, float(ocfg.get("pad", 0.04)), ocfg.get("max_crops_per_class"))
    log.info(f"[ocr] {len(crops)} ground-truth crops from {split}: "
             f"{pd.Series([c['cls_name'] for c in crops]).value_counts().to_dict()}")
    odir = ensure(ctx.out / "ocr")
    frames = []
    for ename, ecfg in _engine_cfgs(ocfg, engines):
        cache = odir / f"ocr_{ename}.csv"
        if cache.exists() and not cfg.get("force", False):
            d = pd.read_csv(cache)
            d["text"] = d.text.fillna("").astype(str)
            d["error"] = d.error.fillna("").astype(str)
            frames.append(d)
            log.info(f"[ocr] {ename}: cached")
            continue
        try:
            d = _run_engine(ctx, ename, ecfg, crops)
            d.to_csv(cache, index=False)
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            log.warning(f"[ocr] engine {ename} unavailable/failed: {e!r}")
    if not frames:
        raise RuntimeError("no OCR engine ran")
    df = pd.concat(frames, ignore_index=True)
    df["empty"] = df.n_chars.fillna(0) == 0
    df.to_csv(odir / "ocr_compare.csv", index=False)
    summ = O.engine_summary(df)
    by_cls = O.engine_summary(df, by_class=True)
    agree = O.agreement(df)
    gold = None
    gpath = ocfg.get("gold_csv")
    if gpath:
        gp = Path(gpath) if Path(gpath).is_absolute() else REPO_ROOT / gpath
        if gp.exists():
            gold = O.gold_scores(df, pd.read_csv(gp, encoding="utf-8-sig", keep_default_na=False))
            log.info(f"[ocr] gold text: {gp} ({int(gold.loc[gold['class'] == 'ALL', 'n'].max()) if len(gold) else 0} crops)")
        else:
            log.info(f"[ocr] gold_csv {gp} not found — CER/WER skipped")
    J.table(summ, "ocr_engines")
    J.table(by_cls, "ocr_engines_by_class")
    J.table(agree.reset_index().rename(columns={"index": "engine"}), "ocr_agreement")
    if gold is not None and len(gold):
        J.table(gold, "ocr_gold_scores")
    DP.plot_ocr(summ, by_cls, agree, gold, J.root / "figures" / "ocr_engines", f"OCR engines on ground-truth {split} crops",
                show)
    O.write_gallery(crops, df, J.path("ocr", "ocr_gallery.html"), f"OCR comparison — {split} ground-truth crops",
                    per_class=int(ocfg.get("gallery_per_class", 6)))
    # hand-made ground truth is deferred to the final stage of the project: the template is opt-in
    tpl = (O.write_gold_template(crops, df, J.root / "ocr" / "gold", per_class=int(ocfg.get("gold_per_class", 20)))
           if ocfg.get("gold_template", False) else None)
    pick, why = O.choose_engine(summ, agree, gold)
    pref = ocfg.get("preferred")
    J.json({"suggested": pick, "reason": why, "preferred": pref}, "ocr_auto_selection", "tables")
    log.info(f"[ocr] suggestion: {pick} — {why}")
    J.note("OCR comparison",
           f"Engines {list(summ.engine)} read the ground-truth crops of the {split} split for classes {classes} "
           f"(crop padded by {ocfg.get('pad', 0.04)} of the box size, crops < 48 px high upscaled). This isolates OCR quality "
           "from detection errors. Without transcriptions we report speed, empty-output rate, engine confidence, script mix "
           "and inter-engine agreement (1 − normalised Levenshtein distance, NFC-normalised, whitespace collapsed). "
           "CER/WER need hand-checked transcriptions; hand-made ground truth is deferred to the final stage of the "
           "project, so this phase reports label-free measures only. "
           "Matplotlib cannot shape Bengali, so OCR text is reviewed in ocr/ocr_gallery.html.")
    if show:
        _display(summ.round(3), agree.round(3))
        if gold is not None and len(gold):
            _display(gold[gold["class"] == "ALL"].round(4))
        log.info(f"[ocr] review the text in {J.root / 'ocr' / 'ocr_gallery.html'}"
                 + (f"; gold template: {tpl}" if tpl else ""))
    return summ


# ====================================================================== part extraction
def _nms(df: pd.DataFrame, iou: float) -> pd.DataFrame:
    """Class-wise NMS per image (RT-DETR outputs are not NMS-ed): torchvision batched_nms (C++/CUDA kernel),
    one group per (image, class)."""
    if df.empty:
        return df
    import torch
    from torchvision.ops import batched_nms

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    grp = df.groupby(["image_id", "cls"]).ngroup().to_numpy()
    keep = batched_nms(torch.as_tensor(df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), device=dev),
                       torch.as_tensor(df.score.to_numpy(np.float32), device=dev),
                       torch.as_tensor(grp, device=dev), float(iou)).cpu().numpy()
    return df.iloc[np.sort(keep)]


def extract_parts(ctx: Phase2, ocr: str = "preferred", splits=("train", "val", "test"), show: bool = True) -> pd.DataFrame:
    """Final detector + chosen OCR on every image -> outputs/<phase>/parts/{parts.csv, cards.csv, crops/}."""
    from concurrent.futures import ThreadPoolExecutor

    from ..eval import ocr as O

    cfg, log, J = ctx.cfg, ctx.logger, ctx.journal
    ecfg = cfg.get("extract", {}) or {}
    ocfg = cfg.get("ocr", {}) or {}
    sel = _final(ctx)
    name = sel["detector"]
    spec = sel["spec"]
    thr = _thr_from_json(sel["thresholds"])
    pdir = ensure(ctx.out / "parts")
    weights = ctx.out / sel["weights"]
    ims = ctx.images[ctx.images.split.isin(splits)]
    job = {"mode": "predict", "job_name": "predict_all", "spec": spec, "weights": str(weights), "paths": list(ims.path),
           "pred_csv": str(pdir / "pred_all.csv"), "out_dir": str(pdir), "conf": 0.001}
    log.info(f"[parts] {name}: predicting {len(ims)} images ...")
    R.run_jobs([job], [_slots(ctx)[0]], poll=2.0)
    if R.result(job) is None:
        raise RuntimeError(f"prediction failed:\n{R.tail(pdir / 'predict_all.log')}")
    pred = to_pixels(pd.read_csv(pdir / "pred_all.csv"), ctx.sizes)
    pred = pred[pred.score.to_numpy() >= pred.cls.map(lambda c: thr.get(int(c), 0.25)).to_numpy()]
    pred = _nms(pred, float(ecfg.get("nms_iou", 0.6))).copy()
    maxk = {CLASS_NAMES.index(k): int(v) for k, v in (ecfg.get("max_per_image", {}) or {}).items()}
    if maxk:
        pred = pred.sort_values("score", ascending=False)
        rank = pred.groupby(["image_id", "cls"]).cumcount().to_numpy()
        cap = pred.cls.map(lambda c: maxk.get(int(c), np.iinfo(np.int64).max)).to_numpy()
        pred = pred[rank < cap].copy()
    pred["name"] = pred.cls.map(lambda c: CLASS_NAMES[int(c)])
    meta = ims.set_index("image_id")
    pred = pred.sort_values(["image_id", "cls", "score"], ascending=[True, True, False]).reset_index(drop=True)
    pred["part_id"] = pred.groupby("image_id").cumcount()
    pred["split"] = pred.image_id.map(meta.split)

    # detection coverage vs ground truth at the operating point, per split
    cov = []
    for s in splits:
        m = DM.match(ctx.gt(s), pred[pred.split == s], ctx.ids(s), C)
        for c in range(C):
            tp, fp, fn = DM.prf_at(m, c, 0.0)
            cov.append({"split": s, "class": CLASS_NAMES[c], "n_gt": int(m.ngt[:, c].sum()), "found": tp, "extra": fp,
                        "missed": fn, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)})
    J.table(pd.DataFrame(cov), "parts_coverage")

    # crops (+ OCR crops in memory)
    pad = float(ecfg.get("pad", 0.04))
    no_crop = set(ecfg.get("no_crop_classes", ["photocard"]))
    max_side = int(ecfg.get("crop_max_side", 1024))
    ocr_cls = set(ocfg.get("classes", ["source", "title", "text", "date", "url", "ad", "speaker"]))
    cdir = pdir / "crops"
    if cdir.exists():
        shutil.rmtree(cdir)
    ocr_items, qr_text = [], {}

    def one(item):
        iid, g = item
        im = DD.load_rgb(meta.at[iid, "path"])
        files, local_ocr, local_qr = {}, [], {}
        for r in g.itertuples():
            cr = _crop(im, r.x1, r.y1, r.x2, r.y2, pad)
            pid = f"{Path(iid).stem}__{r.part_id:02d}_{r.name}"
            if r.name not in no_crop:
                f = cdir / meta.at[iid, "split"] / f"{pid}.jpg"
                f.parent.mkdir(parents=True, exist_ok=True)
                sv = cr.copy()
                sv.thumbnail((max_side, max_side))
                sv.save(f, quality=92)
                files[r.Index] = f.relative_to(pdir).as_posix()
            if r.name in ocr_cls:
                local_ocr.append({"crop_id": pid, "row": r.Index, "image_id": iid, "cls_name": r.name, "image": cr})
            if r.name == "qr_code":
                local_qr[r.Index] = O.decode_qr(cr)
        return files, local_ocr, local_qr

    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(one, list(pred.groupby("image_id"))))
    pred["crop_file"] = ""
    for files, lo, lq in results:
        for k, v in files.items():
            pred.at[k, "crop_file"] = v
        ocr_items += lo
        qr_text.update(lq)
    pred["qr_text"] = pred.index.map(lambda k: qr_text.get(k, ""))
    log.info(f"[parts] {len(pred)} parts from {pred.image_id.nunique()} images cropped in {time.time() - t0:.0f}s; "
             f"OCR on {len(ocr_items)} text parts ...")

    # OCR with the chosen engine
    sug = load_json(J.root / "tables" / "ocr_auto_selection.json") if (J.root / "tables" / "ocr_auto_selection.json").exists() else {}
    if ocr == "preferred":
        engine = ocfg.get("preferred") or sug.get("suggested") or "easyocr"
    elif ocr == "auto":
        engine = sug.get("suggested") or "easyocr"
    else:
        engine = ocr
    ecfgs = dict(_engine_cfgs(ocfg, None))
    od = _run_engine(ctx, engine, ecfgs.get(engine, {}), ocr_items) if ocr_items else pd.DataFrame()
    pred["ocr_engine"] = ""
    pred["text"] = pd.Series([None] * len(pred), index=pred.index, dtype=object)
    pred["ocr_conf"] = np.nan
    if len(od):
        rows = {c["crop_id"]: c["row"] for c in ocr_items}
        for r in od.itertuples(index=False):
            k = rows[r.crop_id]
            pred.at[k, "ocr_engine"], pred.at[k, "text"], pred.at[k, "ocr_conf"] = engine, r.text, r.conf
    pred["is_fake"] = pred.image_id.map(meta.is_fake)
    pred["source"] = pred.image_id.map(meta.source)
    cols = ["image_id", "split", "is_fake", "source", "part_id", "cls", "name", "score", "x1", "y1", "x2", "y2",
            "crop_file", "ocr_engine", "text", "ocr_conf", "qr_text"]
    parts = pred[cols]
    parts.to_csv(pdir / "parts.csv", index=False, encoding="utf-8")

    # one row per card: concatenated text per class, part flags
    cards = ims[["image_id", "split", "is_fake", "source", "width", "height"]].set_index("image_id").copy()
    cards["n_parts"] = parts.groupby("image_id").size().reindex(cards.index).fillna(0).astype(int)
    for n in CLASS_NAMES:
        cards[f"has_{n}"] = parts[parts.name == n].groupby("image_id").size().reindex(cards.index).fillna(0).astype(int)
    for n in sorted(ocr_cls):
        t = parts[(parts.name == n) & parts.text.notna()].sort_values(["image_id", "y1"]).groupby("image_id").text.apply(
            lambda s: " | ".join(x for x in s if x))
        cards[f"text_{n}"] = t.reindex(cards.index).fillna("")
    cards["qr_text"] = parts[parts.qr_text != ""].groupby("image_id").qr_text.apply(" | ".join).reindex(cards.index).fillna("")
    cards.reset_index().to_csv(pdir / "cards.csv", index=False, encoding="utf-8")
    meta_out = {"detector": name, "ocr_engine": engine, "thresholds": sel["thresholds"], "nms_iou": ecfg.get("nms_iou", 0.6),
                "pad": pad, "splits": list(splits), "n_images": int(len(ims)), "n_parts": int(len(parts)),
                "no_crop_classes": sorted(no_crop), "ocr_classes": sorted(ocr_cls)}
    save_json(meta_out, pdir / "parts_meta.json")
    J.json(meta_out, "parts_meta", "tables")
    J.table(parts.groupby(["split", "name"]).size().unstack(fill_value=0).reset_index(), "parts_per_class")
    if len(od):
        J.table(O.engine_summary(od, by_class=True), "parts_ocr_by_class")
    DP.plot_parts_stats(parts, J.root / "figures" / "parts_stats", f"Extracted parts ({name} + {engine})", show)
    _parts_gallery(ctx, parts, cards, J.path("parts", "parts_gallery.html"), int(ecfg.get("gallery_cards", 12)))
    J.note("Part extraction for phases 3-4",
           f"Detector {name} (val-chosen per-class thresholds, class-wise NMS IoU {ecfg.get('nms_iou', 0.6)}) and OCR engine "
           f"{engine} were run on every image of {list(splits)}. outputs/<phase>/parts/parts.csv has one row per detected part "
           "(box, confidence, crop file, OCR text, decoded QR), cards.csv one row per card (text per class). Crops of "
           f"{sorted(no_crop)} are not saved (the box is). Coverage vs ground truth: tables/parts_coverage.csv. NOTE: "
           "the train split was seen by the detector, so its coverage is optimistic.")
    log.info(f"[parts] wrote {pdir / 'parts.csv'} ({len(parts)} parts) and cards.csv ({len(cards)} cards)")
    ctx.journal.write_index(TITLE)
    if show:
        _display(pd.read_csv(J.root / "tables" / "parts_coverage.csv").query("split == 'test'").round(3))
    return parts


def _parts_gallery(ctx: Phase2, parts: pd.DataFrame, cards: pd.DataFrame, out: Path, n: int = 12):
    import html

    from ..eval.ocr import _b64

    rng = np.random.default_rng(0)
    test = cards[cards.split == "test"]
    pool = test if len(test) else cards
    ids = list(pool.index[sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))])
    paths = ctx.images.set_index("image_id").path
    html_parts = ["<html><head><meta charset='utf-8'><title>Extracted parts</title><style>"
                  "body{font-family:'Noto Sans Bengali','Noto Sans',sans-serif;margin:24px;color:#191919}"
                  "td{border-bottom:1px solid #e7e7e7;padding:6px;vertical-align:top;font-size:14px}"
                  "img{max-width:520px;border:1px solid #c2c2c2}</style></head><body><h1>Extracted parts (test cards)</h1>"]
    for iid in ids:
        g = parts[parts.image_id == iid]
        im = DP.draw_boxes(DD.load_rgb(paths[iid]), g, show_score=True)
        rows = "".join(f"<tr><td>{html.escape(r.name)}</td><td>{r.score:.2f}</td><td>{html.escape(r.text if isinstance(r.text, str) else '')}"
                       f"{(' QR: ' + html.escape(r.qr_text)) if r.qr_text else ''}</td></tr>" for r in g.itertuples())
        html_parts.append(f"<h3>{html.escape(iid)}</h3><table><tr><td><img src='data:image/jpeg;base64,{_b64(im, 900)}'>"
                          f"</td><td><table>{rows}</table></td></tr></table>")
    html_parts.append("</body></html>")
    Path(out).write_text("".join(html_parts), encoding="utf-8")


# ====================================================================== download
def package(ctx: Phase2, include_weights: bool = True) -> dict:
    """results zip (research + logs/metrics, no crops), models zip (weights), parts zip (parts.csv, cards.csv, crops)."""
    from ..report.export import package_outputs

    ctx.journal.write_index(TITLE)
    return package_outputs(ctx.out.name, include_weights=include_weights,
                           exclude=["parts/*", "models/*/ultralytics/weights/*"],
                           extra={"parts": ctx.out / "parts"})
