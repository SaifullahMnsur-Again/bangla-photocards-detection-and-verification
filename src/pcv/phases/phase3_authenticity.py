"""PHASE 3 — A4i: does the photocard LOOK real or fake? (design quality, finishing, editing traces)

Notebook flow (each step is one call):

    ctx = p3.prepare(cfg)          # index + cleaning (shared with phase 2), views, design features, dataset figures
    p3.run_models(ctx)             # every model on the dataset's own train/val/test split
    p3.run_loso(ctx)               # leave-one-outlet-out retraining of the models in loso.models
    board = p3.compare(ctx)        # leaderboard, CIs, McNemar, branding attention, masking effect, LOSO
    p3.finalize(ctx, model="preferred")
    p3.package(ctx)

Label: is_fake from classification-detection-dataset-v1/metadata.csv (1 = fake). Model families: EfficientNet-B0 + MLP
(full card / branding-masked), a larger CNN at higher resolution, native-resolution patches with noise residuals,
multi-stream fusion of card + part crops, frozen DINOv2 / SigLIP embeddings + MLP, and design-quality features +
gradient boosting. Thresholds and model choice use VALIDATION only; TEST is reported.
Runs are cached: a model with metrics.json is loaded, not retrained (force: true retrains).
"""
from __future__ import annotations

import gc
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Cfg, save_config
from ..data import authenticity as AD
from ..data import detection as DD
from ..eval import metrics as M
from ..paths import CACHE_DIR, OUTPUT_DIR, RESEARCH_DIR, ensure
from ..report.journal import Journal
from ..utils import get_device, get_logger, load_json, save_json, seed_everything
from ..viz import auth_plots as AP
from ..viz import plots as P
from ..viz.style import figure_file

SPLITS = ("train", "val", "test")
LABELS = ("real", "fake")
QUICK_TEST = {"data.debug_fraction": 0.2, "train.epochs": 2, "loso.epochs": 2, "frozen.epochs": 30,
              "eval.bootstrap": 100}
TORCH_TYPES = ("cnn", "patches", "fusion")
_MODEL_LOCK = threading.Lock()


@dataclass
class Phase3:
    cfg: Cfg
    images: pd.DataFrame
    boxes: pd.DataFrame
    out: Path
    journal: Journal
    logger: object
    device: object
    features: pd.DataFrame | None = None
    parts: pd.DataFrame | None = None       # phase-2 parts.csv (detector boxes + OCR text), optional
    views: dict = field(default_factory=dict)
    _gpu: dict = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _emb_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def y(self) -> np.ndarray:
        return self.images.label.to_numpy()

    def view_spec(self, name: str) -> dict:
        v = {**dict(self.cfg.views[name]), "name": name}
        if v.get("mask") == "branding":
            v["mask"] = list(self.cfg.get_path("data.branding", AD.BRANDING))
        return v

    def view(self, name: str) -> np.ndarray:
        with self._lock:
            if name not in self.views:
                self.views[name] = AD.build_view(self.images, self.boxes, self.view_spec(name), CACHE_DIR,
                                                 log=self.logger.info)
            return self.views[name]

    def view_on(self, name: str, device):
        import torch

        arr = self.view(name)
        with self._lock:
            k = (name, str(device))
            if k not in self._gpu:
                self._gpu[k] = torch.from_numpy(arr).to(device)
            return self._gpu[k]

    def design(self) -> pd.DataFrame:
        with self._lock:
            if self.features is None:
                f = AD.design_features(self.images, self.boxes, CACHE_DIR, log=self.logger.info)
                if self.parts is not None:
                    try:
                        f = pd.concat([f, AD.detection_ocr_features(self.images, self.parts)], axis=1)
                    except Exception as e:  # optional features: never stop the phase on them
                        self.logger.warning(f"[features] detector / OCR features skipped: {e!r}")
                if "_pq_error" in f:
                    n = int(f["_pq_error"].notna().sum())
                    if n:
                        self.logger.warning(f"[features] element-quality features failed on {n} images (NaN)")
                self.features = f
                g = pd.Series([AD.feature_group(c) for c in f.columns if not c.startswith("_")]).value_counts()
                self.logger.info(f"[features] {int(g.sum())} design features by group: {g.to_dict()}")
            return self.features


# ====================================================================== prepare
def prepare(cfg: Cfg) -> Phase3:
    name = cfg.get("phase_name", "phase3_authenticity")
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
    log = get_logger("pcv.phase3", out / "run.log")
    if cfg.get("resume_from"):
        log.info(f"resumed from {resumed}" if resumed else f"resume_from {cfg.resume_from} not found — fresh start")
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = get_device(cfg.get("device", "auto"))
    J = Journal(RESEARCH_DIR / name)
    J.environment()
    save_config(cfg, J.root / "config_resolved.yaml")
    from ..viz import panels as _panels

    _panels.configure(groups=cfg.get_path("viz.panel_groups", [1, 2, 3, 4]), pdf=cfg.get_path("viz.pdf", True),
                      show_panels=cfg.get_path("viz.show_panels", True))
    show = bool(cfg.get_path("viz.show_dataset", True))

    root = DD.resolve_det_root(cfg.data)
    log.info(f"dataset: {root}   device: {device}")
    images, boxes, rep, dropped, dups = DD.build_det_index(cfg.data, root, seed, log.info, CACHE_DIR)
    if debug:
        images, boxes = DD.debug_subset(images, boxes, float(cfg.data.debug_fraction), seed)
        log.info(f"DEBUG subset: {len(images)} images")
    images = images.reset_index(drop=True)
    images["label"] = images.is_fake.astype(int)
    boxes = boxes[boxes.image_id.isin(set(images.image_id))].reset_index(drop=True)
    images.to_csv(out / "auth_images.csv", index=False)
    J.json(rep, "auth_dataset_report", "dataset")
    if len(dups):
        J.table(dups, "duplicate_images", "dataset")
    comp = images.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns=dict(enumerate(LABELS)))
    J.table(comp.reset_index(), "auth_composition", "dataset")
    J.table(images[["image_id", "split", "label", "source", "width", "height"]], "auth_splits", "dataset")
    by_src = images.groupby(["source", "label"]).size().unstack(fill_value=0).rename(columns=dict(enumerate(LABELS)))
    J.table(by_src.reset_index(), "auth_outlets", "dataset")
    log.info("images per split and label:\n" + comp.to_string())
    AP.plot_auth_dataset(images, J.path("dataset", "auth_dataset"), show)
    rng = np.random.default_rng(0)
    tr = images[images.split == "train"]
    k = int(cfg.get_path("viz.samples_per_class", 6))
    pick = [int(i) for lab in (0, 1) for i in rng.choice(tr.index[tr.label == lab], min(k, int((tr.label == lab).sum())),
                                                            replace=False)]
    AP.plot_samples(images, pick, J.path("dataset", "auth_samples"), "Training samples (real first, then fake)", show)

    ctx = Phase3(cfg, images, boxes, out, J, log, device, parts=_load_parts(cfg, log))

    # design-quality features: univariate separability on TRAIN (dataset description, not model selection)
    feats = ctx.design()
    trm = (images.split == "train").to_numpy()
    rows = []
    from sklearn.metrics import roc_auc_score

    for c in feats.columns:
        if c.startswith("_"):
            continue
        v = feats.loc[trm, c].to_numpy(float)
        ok = np.isfinite(v)
        yy = images.label.to_numpy()[trm][ok]
        if ok.sum() > 20 and len(np.unique(yy)) == 2 and np.nanstd(v) > 0:
            rows.append({"feature": c, "group": AD.feature_group(c), "auc": float(roc_auc_score(yy, v[ok])), "n": int(ok.sum()),
                         "mean_real": float(np.nanmean(v[ok][yy == 0])), "mean_fake": float(np.nanmean(v[ok][yy == 1]))})
    fa = pd.DataFrame(rows)
    if len(fa):
        J.table(fa.sort_values("auc"), "design_feature_auc_train", "dataset")
        AP.plot_feature_auc(fa, J.path("dataset", "design_feature_auc"),
                            "Design features that separate real and fake cards (train split, univariate)", show)

    J.note("Design features",
           "Groups (pcv/data/authenticity.py): encoding = file size, dimensions and JPEG settings (how the file was "
           "exported, largely an outlet / platform fingerprint); pixel = whole-card finishing (sharpness, noise, JPEG "
           "blockiness, colourfulness, flat-area share, palette size); part_quality = finishing of each element (photo, "
           "headline, text, date, ad, speaker, outlet name, logo) relative to the whole card, error-level analysis "
           "(re-save at JPEG quality 90) and the spread of sharpness / ELA across elements, at native resolution; "
           "layout = position and size of every annotated part; detector = phase-2 RT-DETR confidence and count per "
           "element; ocr = phase-2 EasyOCR confidence and character statistics of the non-branding elements. "
           "Element features use the annotated boxes; detector / OCR features use phase-2 predictions "
           + ("(found)" if ctx.parts is not None else "(not attached in this run, so absent)") +
           ". The phase-2 detector was trained on the train split, so its train-split outputs are optimistic; val and "
           "test outputs are genuine predictions. Gradient-boosting variants use subsets of the groups to show which "
           "kind of cue carries the decision; permutation importance is summed per element and per group.")

    # what each model sees
    vnames = [v for v in cfg.get_path("viz.view_examples", ["full", "masked", "patches", "crops"]) if v in cfg.views]
    ex = [pick[0], pick[min(1, len(pick) - 1)], pick[len(pick) // 2], pick[-1]] if pick else []
    if ex and vnames:
        AP.plot_view_examples({v: ctx.view(v) for v in vnames}, ex, ctx.y, J.path("dataset", "view_examples"), show)

    branding = ", ".join(cfg.get_path("data.branding", AD.BRANDING))
    try:
        comp_md = comp.to_markdown()
    except ImportError:
        comp_md = "```\n" + comp.to_string() + "\n```"
    J.note("Task and data",
           "Question: does a photocard LOOK real or fake — design quality, finishing, editing traces and other visual "
           "inconsistencies. Label: is_fake from classification-detection-dataset-v1/metadata.csv (1 = fake), the "
           "dataset's own train/val/test split. Image cleaning and de-duplication are shared with phase 2 "
           f"({rep.get('duplicates_within_split_removed', 0)} within-split and {rep.get('duplicates_cross_split', 0)} "
           f"cross-split duplicate images removed, dataset/duplicate_images.csv).\n\n{comp_md}")
    J.note("Branding masking",
           f"Masked views fill the annotated boxes of [{branding}] with the ImageNet mean colour before resizing, so a "
           "model cannot read the outlet's name, logo, URL or QR code and has to judge the design itself. Masked vs "
           "unmasked runs of the same model measure how much a model relies on branding. In deployment the same boxes "
           "come from the phase-2 detector. Grad-CAM mass inside the branding boxes is reported per model.")
    J.note("Evaluation protocol",
           "Given split: thresholds at max F1 on validation, applied to test; test metrics with 95 % bootstrap CIs; "
           "McNemar tests vs the highlighted model with Holm correction. Leave-one-outlet-out (LOSO): every outlet in "
           "turn is removed from training and validation and becomes the test set; the other outlets' train+test "
           "images train the model, their validation images choose the epoch and threshold. Each held-out outlet "
           "contains a single class, so per-fold accuracy is reported (= recall on a fake outlet, specificity on a "
           "real one) and ROC-AUC / balanced accuracy are computed on the predictions pooled over all folds. "
           "The given split shares outlets between train and test; LOSO measures whether the learned cues transfer to "
           "an outlet never seen in training.")
    return ctx


def _load_parts(cfg: Cfg, log) -> pd.DataFrame | None:
    """Phase-2 parts.csv (attach the phase-2 notebook output on Kaggle); None if not found."""
    from ..paths import find_input

    hint = cfg.get_path("data.phase2_parts", "phase2_detection/parts")
    cands = []
    try:
        cands.append(find_input(["parts.csv", "cards.csv"], hint=hint))
    except FileNotFoundError:
        pass
    cands.append(OUTPUT_DIR / "phase2_detection" / "parts")
    for d in cands:
        if (d / "parts.csv").exists():
            p = pd.read_csv(d / "parts.csv", encoding="utf-8")
            log.info(f"phase-2 parts: {d / 'parts.csv'} ({len(p)} detected parts, {p.image_id.nunique()} images) "
                     "-> detector + OCR features")
            return p
    log.warning("phase-2 parts.csv not found (attach the phase-2 notebook output) — detector / OCR features skipped")
    return None


# ====================================================================== specs / splits
def model_specs(cfg: Cfg) -> list[dict]:
    base = {k: v for k, v in (cfg.get("model_defaults", {}) or {}).items()}
    out = []
    for m in cfg.models:
        s = {**base, **m}
        s.setdefault("img_size", int(cfg.views[s["view"]]["size"]) if s.get("view") in cfg.views else 384)
        out.append(s)
    return out


def _spec(ctx: Phase3, name: str) -> dict:
    for s in model_specs(ctx.cfg):
        if s["name"] == name:
            return s
    raise KeyError(f"model {name!r} not in config")


def splits_for(ctx: Phase3, protocol: str) -> np.ndarray:
    s = ctx.images.split.to_numpy().copy()
    if protocol == "given":
        return s
    held = ctx.images.source.to_numpy() == protocol.split(":", 1)[1]
    return np.where(held, "test", np.where(s == "val", "val", "train"))


def _mdir(ctx: Phase3, name: str, protocol: str) -> Path:
    if protocol == "given":
        return ctx.out / "models" / name
    return ctx.out / "loso" / name / protocol.split(":", 1)[1]


def _tcfg(ctx: Phase3, spec: dict, protocol: str) -> dict:
    cfg = ctx.cfg
    t = {**cfg.train, **{k: spec[k] for k in ("lr", "epochs", "weight_decay", "freeze_backbone_epochs", "monitor",
                                               "patience", "label_smoothing") if k in spec}}
    if protocol != "given" and cfg.get_path("loso.epochs"):
        t["epochs"] = int(cfg.loso.epochs)
    t.setdefault("progress", cfg.get_path("viz.progress", "auto") if protocol == "given" else "off")
    t["channels_last"] = cfg.get_path("compute.channels_last", True)
    return t


# ====================================================================== training back-ends
def _torch_loaders(ctx: Phase3, spec: dict, device, idx: dict, mean, std) -> dict:
    from ..data.gpu_loader import GPUBatchLoader

    cfg, y, seed = ctx.cfg, ctx.y, int(ctx.cfg.get("seed", 42))
    bs, size, t = int(spec["batch_size"]), int(spec["img_size"]), spec["type"]
    mult = int(cfg.get_path("compute.eval_batch_mult", 2))
    aug = dict(cfg.get("augment", {}) or {})
    cl = bool(cfg.get_path("compute.channels_last", True))
    out = {}
    for s in SPLITS:
        tr = s == "train"
        if t == "cnn":
            out[s] = GPUBatchLoader(ctx.view_on(spec["view"], device), y, idx[s], bs if tr else bs * mult, size, mean,
                                    std, tr, aug, seed, bool(spec.get("balanced_sampler", False)) and tr, cl)
        elif t == "patches":
            P_ = ctx.view(spec["view"]).shape[1]
            out[s] = AD.PatchLoader(ctx.view_on(spec["view"], device), y, idx[s],
                                    bs if tr else max(2, bs * int(spec.get("k_train", 2)) // P_), mean, std, tr,
                                    int(spec.get("k_train", 2)), float(aug.get("hflip", 0.0)), seed)
        elif t == "fusion":
            cv = spec["crops_view"]
            pres = AD.presence(ctx.images, ctx.boxes, list(ctx.view_spec(cv)["classes"]))
            out[s] = AD.FusionLoader(ctx.view_on(spec["view"], device), ctx.view_on(cv, device), pres, y, idx[s],
                                     bs if tr else bs * mult, size, mean, std, tr, aug, seed, cl)
    return out


def _train_torch(ctx: Phase3, spec: dict, device, idx: dict, mdir: Path, protocol: str, label: str):
    import torch

    from ..models import authenticity as AM
    from ..train.classifier import predict_proba, train_classifier
    from ..viz.live import LiveCurves

    n_crops = len(ctx.view_spec(spec["crops_view"])["classes"]) if spec["type"] == "fusion" else 0
    with _MODEL_LOCK:
        torch.manual_seed(int(ctx.cfg.get("seed", 42)))
        model = AM.build(spec, pretrained=True, n_crops=n_crops)
    mean, std = AM.norm_stats(model)
    loaders = _torch_loaders(ctx, spec, device, idx, mean, std)
    y = ctx.y[idx["train"]]
    counts = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
    live = LiveCurves(label, enabled=bool(ctx.cfg.get_path("viz.live_plot", True)) and protocol == "given")
    hist = train_classifier(model, loaders, _tcfg(ctx, spec, protocol), mdir, device, ctx.logger,
                            class_counts=counts, name=label, on_epoch_end=live)
    model = model.to(device)
    _, pv, _ = predict_proba(model, loaders["val"], device)
    _, pt, _ = predict_proba(model, loaders["test"], device)
    return hist, pv, pt, model


def _embeddings(ctx: Phase3, spec: dict, device) -> np.ndarray:
    """Frozen backbone features of every image (fp16 on GPU), cached in outputs/<phase>/embeddings/."""
    import timm
    import torch
    import torch.nn.functional as F

    f = ctx.out / "embeddings" / f"{spec['name']}.npy"
    with ctx._emb_lock:
        if f.exists():
            return np.load(f)
        t0 = time.perf_counter()
        m = timm.create_model(spec["timm"], pretrained=True, num_classes=0, **(spec.get("timm_kwargs") or {}))
        m = m.eval().to(device)
        cfg_ = getattr(m, "pretrained_cfg", {}) or {}
        mean = torch.tensor(cfg_.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
        std = torch.tensor(cfg_.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
        cache = ctx.view_on(spec["view"], device)
        size, bs, outs = int(spec["img_size"]), int(spec.get("batch_size", 32)), []
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            for b in range(0, len(cache), bs):
                x = cache[b:b + bs].permute(0, 3, 1, 2).float().div_(255)
                if x.shape[-1] != size:
                    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
                outs.append(m((x - mean) / std).float().cpu().numpy())
        emb = np.concatenate(outs)
        ensure(f.parent)
        np.save(f, emb)
        save_json({"timm": spec["timm"], "dim": int(emb.shape[1]), "seconds": time.perf_counter() - t0,
                   "params_M": sum(p.numel() for p in m.parameters()) / 1e6}, f.with_suffix(".json"))
        ctx.logger.info(f"  [{spec['name']}] embeddings {emb.shape} in {time.perf_counter() - t0:.0f}s")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return emb


def _hist_row(ep, lr, tl, ta, vl, yv, pv, t0) -> dict:
    vm = M.binary_metrics(yv, pv, 0.5)
    return {"epoch": ep, "lr": lr, "backbone_frozen": False, "train_loss": tl, "train_acc": ta, "val_loss": vl,
            "val_acc": vm["accuracy"], "val_f1": vm["f1"], "val_roc_auc": vm["roc_auc"], "val_pr_auc": vm["pr_auc"],
            "val_recall": vm["recall"], "val_specificity": vm["specificity"], "epoch_time_s": time.perf_counter() - t0,
            "train_time_s": time.perf_counter() - t0, "gpu_mem_gb": 0.0}


def _train_frozen(ctx: Phase3, spec: dict, device, idx: dict, mdir: Path, protocol: str, label: str):
    """MLP head on frozen embeddings (full batch on GPU, early stopping on validation loss)."""
    import torch
    import torch.nn.functional as F

    from ..models.authenticity import MLPHead

    fcfg = ctx.cfg.get("frozen", {}) or {}
    emb = _embeddings(ctx, spec, device)
    mu, sd = emb[idx["train"]].mean(0), emb[idx["train"]].std(0) + 1e-6
    X = torch.tensor((emb - mu) / sd, dtype=torch.float32, device=device)
    Y = torch.tensor(ctx.y, dtype=torch.long, device=device)
    tr, va, te = (torch.as_tensor(idx[s], device=device) for s in SPLITS)
    torch.manual_seed(int(ctx.cfg.get("seed", 42)))
    head = MLPHead(X.shape[1], int(spec.get("head_hidden", 256)), float(spec.get("head_dropout", 0.3))).to(device)
    n0, n1 = int((ctx.y[idx["train"]] == 0).sum()), int((ctx.y[idx["train"]] == 1).sum())
    w = torch.tensor([(n0 + n1) / (2 * max(n0, 1)), (n0 + n1) / (2 * max(n1, 1))], device=device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(fcfg.get("lr", 1e-3)), weight_decay=float(fcfg.get("weight_decay", 0.05)))
    epochs, patience = int(fcfg.get("epochs", 300)), int(fcfg.get("patience", 40))
    best, bad, hist, t0 = np.inf, 0, [], time.perf_counter()
    for ep in range(1, epochs + 1):
        head.train()
        logits = head(X[tr])
        loss = F.cross_entropy(logits, Y[tr], weight=w, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            lv = head(X[va])
            vl = float(F.cross_entropy(lv, Y[va]))
            pv = torch.softmax(lv, 1)[:, 1].cpu().numpy()
        row = _hist_row(ep, opt.param_groups[0]["lr"], float(loss), float((logits.argmax(1) == Y[tr]).float().mean()),
                        vl, ctx.y[idx["val"]], pv, t0)
        row["is_best"] = vl < best - 1e-6
        hist.append(row)
        if row["is_best"]:
            best, bad = vl, 0
            torch.save(head.state_dict(), mdir / "head.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(torch.load(mdir / "head.pt", map_location=device))
    np.savez(mdir / "head_norm.npz", mu=mu, sd=sd)
    head.eval()
    with torch.no_grad():
        pv = torch.softmax(head(X[va]), 1)[:, 1].cpu().numpy()
        pt = torch.softmax(head(X[te]), 1)[:, 1].cpu().numpy()
    h = pd.DataFrame(hist)
    h.to_csv(mdir / "history.csv", index=False)
    ctx.logger.info(f"  [{label}] head: {len(h)} epochs, best val loss {best:.4f}")
    return h, pv, pt, head


def _feature_matrix(ctx: Phase3, groups=None) -> tuple[np.ndarray, list[str]]:
    """Design features, optionally restricted to groups (encoding | pixel | layout, see data.authenticity)."""
    f = ctx.design()
    cols = [c for c in f.columns if not c.startswith("_") and (not groups or AD.feature_group(c) in set(groups))]
    return f[cols].to_numpy(float), cols


def _train_gbm(ctx: Phase3, spec: dict, device, idx: dict, mdir: Path, protocol: str, label: str):
    """Histogram gradient boosting on design features; number of trees chosen on validation log-loss."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, cols = _feature_matrix(ctx, spec.get("feature_groups"))
    y = ctx.y
    seed = int(ctx.cfg.get("seed", 42))
    kw = dict(learning_rate=float(spec.get("learning_rate", 0.05)), max_leaf_nodes=int(spec.get("max_leaf_nodes", 15)),
              l2_regularization=float(spec.get("l2", 1.0)), class_weight="balanced", early_stopping=False,
              random_state=seed)
    t0 = time.perf_counter()
    clf = HistGradientBoostingClassifier(max_iter=int(spec.get("max_iter", 500)), **kw).fit(X[idx["train"]], y[idx["train"]])
    rows, best_it, best = [], 1, np.inf
    tr_stage = clf.staged_predict_proba(X[idx["train"]])
    for it, (ptr, pva) in enumerate(zip(tr_stage, clf.staged_predict_proba(X[idx["val"]])), 1):
        if it % 5 and it != clf.n_iter_:
            continue
        yv, yt = y[idx["val"]], y[idx["train"]]
        vl = M.binary_metrics(yv, pva[:, 1])["log_loss"]
        tl = M.binary_metrics(yt, ptr[:, 1])["log_loss"]
        r = _hist_row(it, kw["learning_rate"], tl, float(((ptr[:, 1] >= 0.5) == yt).mean()), vl, yv, pva[:, 1], t0)
        rows.append(r)
        if vl < best - 1e-6:
            best, best_it = vl, it
    h = pd.DataFrame(rows)
    h["is_best"] = h.epoch == best_it
    h.to_csv(mdir / "history.csv", index=False)
    clf = HistGradientBoostingClassifier(max_iter=best_it, **kw).fit(X[idx["train"]], y[idx["train"]])
    joblib.dump({"model": clf, "features": cols}, mdir / "model.joblib")
    pv, pt = clf.predict_proba(X[idx["val"]])[:, 1], clf.predict_proba(X[idx["test"]])[:, 1]
    if protocol == "given":
        from sklearn.inspection import permutation_importance

        imp = permutation_importance(clf, X[idx["val"]], y[idx["val"]], scoring="neg_log_loss", n_repeats=10,
                                     random_state=0)
        pd.DataFrame({"feature": cols, "mean": imp.importances_mean, "std": imp.importances_std}).to_csv(
            mdir / "importance.csv", index=False)
    ctx.logger.info(f"  [{label}] {best_it} trees (validation log-loss {best:.4f})")
    return h, pv, pt, clf


BACKENDS = {"cnn": _train_torch, "patches": _train_torch, "fusion": _train_torch, "frozen": _train_frozen,
            "features": _train_gbm}


# ====================================================================== one model
def _threshold(cfg: Cfg, yv, pv) -> tuple[float, str]:
    op = cfg.get_path("eval.operating_point", "max_f1")
    if op == "0.5":
        return 0.5, op
    if str(op).startswith("recall@"):
        return M.threshold_at_recall(yv, pv, float(op.split("@")[1])), op
    return M.threshold_max_f1(yv, pv), "max_f1"


def _branding_cam(ctx: Phase3, spec: dict, model, device, test_idx: np.ndarray, rdir: Path, title: str, show: bool):
    """Grad-CAM on test images: grid for the paper + share of CAM mass inside the branding boxes."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from ..models.authenticity import norm_stats
    from ..viz.gradcam import gradcam
    from ..viz.style import PLOT_LOCK

    arr = ctx.view(spec["view"])
    S, size = arr.shape[1], int(spec["img_size"])
    mean, std = norm_stats(model)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    brand = set(ctx.cfg.get_path("data.branding", AD.BRANDING))
    bx = ctx.boxes[ctx.boxes.name.isin(brand)].groupby("image_id")
    groups = {k: g for k, g in bx}
    n_max = int(ctx.cfg.get_path("viz.cam_stat_images", 200))
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(test_idx, min(n_max, len(test_idx)), replace=False))
    masses, areas, cams_all = [], [], {}
    for b in range(0, len(sel), 16):
        ii = sel[b:b + 16]
        x = torch.from_numpy(arr[ii]).to(device).permute(0, 3, 1, 2).float().div_(255)
        if S != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        cams = gradcam(model, (x - mean_t) / std_t, 1)
        if cams is None:
            return None
        cams = F.interpolate(torch.from_numpy(cams).unsqueeze(1), size=(S, S), mode="bilinear",
                             align_corners=False)[:, 0].numpy()
        for k, i in enumerate(ii):
            r = ctx.images.iloc[i]
            m = np.zeros((S, S), bool)
            g = groups.get(r.image_id)
            if g is not None:
                for x1, y1, x2, y2 in zip(g.x1, g.y1, g.x2, g.y2):
                    m[int(y1 * S / r.height):int(np.ceil(y2 * S / r.height)),
                      int(x1 * S / r.width):int(np.ceil(x2 * S / r.width))] = True
            c = cams[k]
            if m.any() and c.sum() > 0:
                masses.append(float(c[m].sum() / c.sum()))
                areas.append(float(m.mean()))
            cams_all[int(i)] = c
    # grid: 6 real + 6 fake test images
    pick, order = [], [int(i) for i in rng.permutation(list(cams_all))]
    for lab in (0, 1):
        pick += [i for i in order if ctx.y[i] == lab][:6]
    imgs = [Image.fromarray(arr[i]) for i in pick]
    with PLOT_LOCK:
        P.plot_cam_grid(imgs, [cams_all[i] for i in pick], [f"{LABELS[ctx.y[i]]} · {ctx.images.source.iat[i][:14]}"
                                                            for i in pick],
                        rdir / "gradcam", f"{title} — Grad-CAM for class 'fake'", show)
    if not masses:
        return None
    return {"cam_branding_mass": float(np.mean(masses)), "branding_area": float(np.mean(areas)),
            "cam_branding_lift": float(np.mean(masses) / max(np.mean(areas), 1e-9)), "cam_images": len(masses)}


def run_model(ctx: Phase3, spec: dict, protocol: str = "given", device=None, pos: str = "") -> dict:
    """Train + evaluate one model under one protocol ("given" or "loso:<outlet>")."""
    import torch

    from ..viz.style import PLOT_LOCK

    cfg, log = ctx.cfg, ctx.logger
    device = device or ctx.device
    name = spec["name"]
    mdir = ensure(_mdir(ctx, name, protocol))
    if (mdir / "metrics.json").exists() and not cfg.get("force", False):
        log.info(f"[{protocol}] {name}: cached (metrics.json exists) — skipped; set force: true to retrain")
        return load_json(mdir / "metrics.json")
    given = protocol == "given"
    label = name if given else f"{name} [{protocol}]"
    t0 = time.perf_counter()
    log.info(f"{'=' * 12} [{protocol} {pos}] {name} on {device} ({spec['type']}, {spec.get('timm', 'design features')}, "
             f"view {spec.get('view', '-')}) {'=' * 12}")
    split = splits_for(ctx, protocol)
    idx = {s: np.where(split == s)[0] for s in SPLITS}
    hist, pv, pt, model = BACKENDS[spec["type"]](ctx, spec, device, idx, mdir, protocol, label)
    y = ctx.y
    yv, yt = y[idx["val"]], y[idx["test"]]
    thr, op = _threshold(cfg, yv, pv)
    val_op, test_op = M.binary_metrics(yv, pv, thr), M.binary_metrics(yt, pt, thr)
    test_df = ctx.images.iloc[idx["test"]].reset_index(drop=True)
    preds = pd.concat([ctx.images.iloc[idx["val"]][["image_id", "split", "source", "label"]].assign(prob=pv),
                       test_df[["image_id", "split", "source", "label"]].assign(prob=pt)])
    preds["eval_split"] = ["val"] * len(pv) + ["test"] * len(pt)
    preds["pred"] = (preds.prob >= thr).astype(int)
    preds.to_csv(mdir / "predictions.csv", index=False)
    best_row = hist[hist.is_best].iloc[-1] if hist.is_best.any() else hist.iloc[-1]
    summary = {"model": name, "type": spec["type"], "timm": spec.get("timm", ""), "view": spec.get("view", ""),
               "img_size": spec.get("img_size"), "protocol": protocol, "epochs_run": int(hist.epoch.max()),
               "best_epoch": int(best_row.epoch), "train_time_s": time.perf_counter() - t0,
               "operating_point": op, "threshold": thr, "val_roc_auc": val_op["roc_auc"], "val_f1": val_op["f1"],
               "val_log_loss": val_op["log_loss"], "val_balanced_accuracy": val_op["balanced_accuracy"]}
    full = {"summary": summary, "val": val_op, "spec": spec}
    if given:
        nb = int(cfg.get_path("eval.bootstrap", 1000))
        test_05 = M.binary_metrics(yt, pt, 0.5)
        cis = {m: M.bootstrap_ci(yt, pt, thr, m, n=nb) for m in ("roc_auc", "f1", "balanced_accuracy")}
        summary.update({f"test_{k}": v for k, v in test_op.items() if k != "threshold"})
        for m, (lo, hi) in cis.items():
            summary[f"test_{m}_ci_lo"], summary[f"test_{m}_ci_hi"] = lo, hi
        summary["test_acc_at_0.5"] = test_05["accuracy"]
        full.update({"test": test_op, "test_at_0.5": test_05,
                     "test_per_source": M.per_group_accuracy(yt, pt, test_df.source.to_numpy(), thr)})
        rdir = ensure(ctx.journal.root / "models" / name)
        shutil.copy(mdir / "history.csv", rdir / "history.csv")
        show_keys = set(cfg.get_path("viz.show_per_model", []) or [])
        title = f"{name}"
        with PLOT_LOCK:
            P.plot_history(hist, rdir / "history", title, "history" in show_keys)
            P.plot_confusions({"val": val_op, "test": test_op}, rdir / "confusion", f"{title} — confusion @ {op}",
                              labels=LABELS, show="confusion" in show_keys)
            P.plot_roc_pr({"val": (yv, pv), "test": (yt, pt)}, rdir / "roc_pr", title, "roc_pr" in show_keys)
            P.plot_calibration_and_scores(yt, pt, thr, rdir / "calibration", title, "calibration" in show_keys,
                                          labels=LABELS)
            wrong = np.where((pt >= thr).astype(int) != yt)[0]
            wrong = wrong[np.argsort(-np.abs(pt[wrong] - thr))][:12]
            if len(wrong):
                gi = [int(idx["test"][w]) for w in wrong]
                AP.plot_samples(ctx.images, gi, rdir / "errors", f"{title} — test errors ({int(len(np.where((pt >= thr) != yt)[0]))})",
                                "errors" in show_keys)
        if spec["type"] == "cnn":
            try:
                cam = _branding_cam(ctx, spec, model, device, idx["test"], rdir, title, "gradcam" in show_keys)
                if cam:
                    summary.update(cam)
            except Exception as e:  # CAM is an analysis aid, never fail the run on it
                log.info(f"  [{name}] grad-cam skipped: {e!r}")
        if spec["type"] == "features" and (mdir / "importance.csv").exists():
            imp = pd.read_csv(mdir / "importance.csv")
            shutil.copy(mdir / "importance.csv", rdir / "importance.csv")
            AP.plot_importance(imp, rdir / "importance", f"{title} — permutation importance (validation)",
                               "importance" in show_keys)
            imp["element"] = imp.feature.map(AD.feature_element)
            imp["group"] = imp.feature.map(AD.feature_group)
            for key in ("element", "group"):
                agg = imp.groupby(key, as_index=False).agg(mean=("mean", "sum"), std=("std", lambda s: float(np.sqrt((s ** 2).sum()))))
                agg.to_csv(rdir / f"importance_by_{key}.csv", index=False)
                AP.plot_importance(agg.rename(columns={key: "feature"}), rdir / f"importance_by_{key}",
                                   f"{title} — importance per card {key} (sum of its features)", "importance" in show_keys)
        save_json(full, rdir / "metrics.json")
        log.info(f"  [{name}] test @{op}: acc {test_op['accuracy']:.4f} bal-acc {test_op['balanced_accuracy']:.4f} "
                 f"f1 {test_op['f1']:.4f} auc {test_op['roc_auc']:.4f} | {(time.perf_counter() - t0) / 60:.1f} min")
    else:
        held = protocol.split(":", 1)[1]
        lab = int(np.round(yt.mean())) if len(yt) else -1
        summary.update({"held_out": held, "held_label": LABELS[lab] if lab >= 0 else "?", "held_n": int(len(yt)),
                        "held_accuracy": float(((pt >= thr).astype(int) == yt).mean()) if len(yt) else np.nan,
                        "held_accuracy_at_0.5": float(((pt >= 0.5).astype(int) == yt).mean()) if len(yt) else np.nan,
                        "held_mean_p_fake": float(pt.mean()) if len(pt) else np.nan})
        log.info(f"  [{label}] unseen outlet {held} ({summary['held_label']}, n={len(yt)}): accuracy "
                 f"{summary['held_accuracy']:.3f} (mean P(fake) {summary['held_mean_p_fake']:.3f})")
    save_json(full, mdir / "metrics.json")
    del model
    gc.collect()
    if getattr(device, "type", "") == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return full


# ====================================================================== job runner
def _devices(ctx: Phase3) -> list:
    import torch

    if ctx.device.type != "cuda":
        return [ctx.device]
    n = torch.cuda.device_count()
    return [torch.device(f"cuda:{i}") for i in range(n)] if n > 1 else [torch.device("cuda:0")]


def _run_jobs(ctx: Phase3, jobs: list[tuple[dict, str]]) -> None:
    """One worker thread per GPU pulls (spec, protocol) jobs from a queue; a failure is logged and skipped."""
    import queue
    import traceback

    log, devices = ctx.logger, _devices(ctx)
    todo: queue.Queue = queue.Queue()
    for k, j in enumerate(jobs, 1):
        todo.put((k, j))

    def worker(device):
        while True:
            try:
                k, (spec, protocol) = todo.get_nowait()
            except queue.Empty:
                return
            try:
                run_model(ctx, spec, protocol, device, f"{k}/{len(jobs)}")
            except Exception as e:
                log.error(f"[{protocol}] {spec['name']} FAILED: {e!r}\n{traceback.format_exc()}")
                save_json({"error": repr(e), "traceback": traceback.format_exc()},
                          ensure(_mdir(ctx, spec["name"], protocol)) / "error.json")

    if len(devices) == 1:
        worker(devices[0])
    else:
        th = [threading.Thread(target=worker, args=(d,), daemon=True, name=f"p3-{d}") for d in devices]
        for t in th:
            t.start()
        for t in th:
            t.join()


def _prebuild_views(ctx: Phase3, specs: list[dict]) -> None:
    """Decode the views the jobs need once, up front (avoids two threads decoding in parallel)."""
    need = []
    for s in specs:
        for v in (s.get("view"), s.get("crops_view")):
            if v and v not in need:
                need.append(v)
    for v in need:
        ctx.view(v)
    if any(s["type"] == "features" for s in specs):
        ctx.design()


def run_models(ctx: Phase3, only: list[str] | None = None) -> pd.DataFrame:
    """Every configured model on the given split (2 GPUs in parallel), then sequential speed benchmarks."""
    specs = [s for s in model_specs(ctx.cfg) if not only or s["name"] in only]
    ctx.logger.info(f"[given] {len(specs)} models: {', '.join(s['name'] for s in specs)}")
    t0 = time.perf_counter()
    _prebuild_views(ctx, specs)
    _run_jobs(ctx, [(s, "given") for s in specs])
    ctx.logger.info(f"[given] training done in {(time.perf_counter() - t0) / 60:.1f} min — speed benchmarks ...")
    for s in specs:
        try:
            profile(ctx, s)
        except Exception as e:  # benchmarks are secondary, never fail the phase on them
            ctx.logger.warning(f"[profile] {s['name']}: {e!r}")
    return load_board(ctx)


def run_loso(ctx: Phase3, only: list[str] | None = None) -> pd.DataFrame:
    """Leave-one-outlet-out: each outlet in turn is unseen in training (models in loso.models)."""
    lcfg = ctx.cfg.get("loso", {}) or {}
    if not lcfg.get("enabled", True):
        ctx.logger.info("[loso] disabled (loso.enabled: false)")
        return pd.DataFrame()
    names = only or list(lcfg.get("models", []))
    specs = [s for s in model_specs(ctx.cfg) if s["name"] in names]
    sources = list(lcfg.get("sources") or sorted(ctx.images.source.unique()))
    jobs = [(s, f"loso:{src}") for s in specs for src in sources]
    ctx.logger.info(f"[loso] {len(specs)} models × {len(sources)} outlets = {len(jobs)} runs "
                    f"({lcfg.get('epochs', 'config')} epochs each)")
    t0 = time.perf_counter()
    _prebuild_views(ctx, specs)
    _run_jobs(ctx, jobs)
    ctx.logger.info(f"[loso] done in {(time.perf_counter() - t0) / 60:.1f} min")
    return loso_tables(ctx)[1]


# ====================================================================== speed
def _time_gpu(model, make, runs: int = 30) -> dict:
    import torch

    dev = torch.device("cuda:0")
    model = model.eval().to(dev)
    out = {}
    for bs in (1, 32):
        x = make(bs, dev)
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for _ in range(5):
                    model(x)
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(runs):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    model(x)
                    e.record()
                    torch.cuda.synchronize(dev)
                    ts.append(s.elapsed_time(e))
        except RuntimeError as err:
            out[f"gpu_fp16_bs{bs}_error"] = repr(err)[:120]
            torch.cuda.empty_cache()
            continue
        med = float(np.median(ts))
        if bs == 1:
            out["gpu_fp16_bs1_ms"] = med
        else:
            out["gpu_imgs_per_s"] = bs * 1000 / med
    model.to("cpu")
    torch.cuda.empty_cache()
    return out


def profile(ctx: Phase3, spec: dict) -> dict | None:
    """Params + GPU fp16 latency (batch 1) and throughput (batch 32) of a trained model, merged into metrics.json."""
    import torch

    from ..models import authenticity as AM

    mdir = _mdir(ctx, spec["name"], "given")
    f = mdir / "metrics.json"
    if not f.exists():
        return None
    full = load_json(f)
    if "params_M" in full["summary"] and not ctx.cfg.get("force", False):
        return full
    t, prof = spec["type"], {}
    if t == "features":
        feats = ctx.design()
        prof["params_M"] = 0.0
        prof["cpu_feature_ms"] = float(feats["_ms"].median())
    else:
        size = int(spec["img_size"])
        if t == "frozen":
            import timm

            model = timm.create_model(spec["timm"], pretrained=False, num_classes=0, **(spec.get("timm_kwargs") or {}))
            make = lambda bs, d: torch.randn(bs, 3, size, size, device=d)  # noqa: E731
        else:
            vs = ctx.view_spec(spec["view"])
            n_crops = len(ctx.view_spec(spec["crops_view"])["classes"]) if t == "fusion" else 0
            model = AM.build(spec, pretrained=False, n_crops=n_crops)
            model.load_state_dict(torch.load(mdir / "best.pt", map_location="cpu"))
            if t == "cnn":
                make = lambda bs, d: torch.randn(bs, 3, size, size, device=d)  # noqa: E731
            elif t == "patches":
                n, s = int(vs.get("n", 9)), int(vs["size"])
                make = lambda bs, d: torch.randn(bs, n, 3, s, s, device=d)  # noqa: E731
            else:
                c = int(ctx.view_spec(spec["crops_view"])["size"])
                make = lambda bs, d: {"full": torch.randn(bs, 3, size, size, device=d),  # noqa: E731
                                      "crops": torch.randn(bs, n_crops, 3, c, c, device=d),
                                      "present": torch.ones(bs, n_crops, device=d)}
        prof["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        if torch.cuda.is_available():
            prof.update(_time_gpu(model, make))
        del model
    full["summary"].update(prof)
    save_json(full, f)
    rf = ctx.journal.root / "models" / spec["name"] / "metrics.json"
    if rf.exists():
        save_json(full, rf)
    if t == "features":
        ctx.logger.info(f"  [{spec['name']}] CPU feature extraction {prof['cpu_feature_ms']:.0f} ms / image (median)")
    else:
        ctx.logger.info(f"  [{spec['name']}] {prof.get('params_M', 0):.2f} M params | GPU fp16 bs1 "
                        f"{prof.get('gpu_fp16_bs1_ms', float('nan')):.2f} ms | {prof.get('gpu_imgs_per_s', float('nan')):.0f} img/s")
    gc.collect()
    return full


# ====================================================================== comparison
BOARD_COLS = ["model", "type", "view", "img_size", "params_M", "gpu_fp16_bs1_ms", "gpu_imgs_per_s", "cpu_feature_ms",
              "epochs_run", "best_epoch", "train_time_s", "threshold", "val_roc_auc", "val_log_loss",
              "test_accuracy", "test_balanced_accuracy", "test_balanced_accuracy_ci_lo", "test_balanced_accuracy_ci_hi",
              "test_precision", "test_recall", "test_specificity", "test_f1", "test_f1_ci_lo", "test_f1_ci_hi",
              "test_mcc", "test_roc_auc", "test_roc_auc_ci_lo", "test_roc_auc_ci_hi", "test_ece", "test_brier",
              "test_fp", "test_fn", "cam_branding_mass", "branding_area", "cam_branding_lift",
              "loso_pooled_auc", "loso_pooled_bal_acc", "loso_min_outlet_acc"]


def load_board(ctx: Phase3) -> pd.DataFrame:
    rows = []
    for s in model_specs(ctx.cfg):
        f = _mdir(ctx, s["name"], "given") / "metrics.json"
        if f.exists():
            rows.append(load_json(f)["summary"])
    return pd.DataFrame(rows)


def loso_tables(ctx: Phase3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-fold rows, per-model pooled summary)."""
    root = ctx.out / "loso"
    rows, pooled = [], []
    if not root.exists():
        return pd.DataFrame(), pd.DataFrame()
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        preds = []
        for fold in sorted(p for p in mdir.iterdir() if p.is_dir()):
            if not (fold / "metrics.json").exists():
                continue
            rows.append(load_json(fold / "metrics.json")["summary"])
            pr = pd.read_csv(fold / "predictions.csv")
            preds.append(pr[pr.eval_split == "test"])
        if preds:
            pr = pd.concat(preds)
            y, p, yhat = pr.label.to_numpy(), pr.prob.to_numpy(), pr.pred.to_numpy()
            from sklearn.metrics import balanced_accuracy_score, roc_auc_score

            per = (pr.pred == pr.label).groupby(pr.source).mean()
            pooled.append({"model": mdir.name, "folds": len(preds), "n": len(pr),
                           "pooled_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
                           "pooled_bal_acc": float(balanced_accuracy_score(y, yhat)) if len(np.unique(y)) == 2 else np.nan,
                           "min_outlet_acc": float(per.min()), "mean_outlet_acc": float(per.mean())})
    return pd.DataFrame(rows), pd.DataFrame(pooled)


def compare(ctx: Phase3, show: bool = True) -> pd.DataFrame:
    cfg, J, log = ctx.cfg, ctx.journal, ctx.logger
    df = load_board(ctx)
    if df.empty:
        log.info("nothing trained yet")
        return df
    folds, pooled = loso_tables(ctx)
    if len(pooled):
        m = pooled.set_index("model")
        df["loso_pooled_auc"] = df.model.map(m.pooled_auc)
        df["loso_pooled_bal_acc"] = df.model.map(m.pooled_bal_acc)
        df["loso_min_outlet_acc"] = df.model.map(m.min_outlet_acc)
    sel = cfg.get("selection", {}) or {}
    auto_pick, why = select_auto(df, sel)
    preferred = cfg.get("preferred")
    pick = preferred if preferred in set(df.model) else auto_pick
    log.info(f"auto-selection suggestion: {why}" + (f" | preferred (config): {preferred}" if preferred else ""))
    fig = J.root / "figures"
    board = df[[c for c in BOARD_COLS if c in df]].sort_values(sel.get("metric", "val_roc_auc"), ascending=False)
    J.table(board, "auth_leaderboard")
    P.plot_metric_bars(df, ["test_balanced_accuracy", "test_f1", "test_roc_auc", "test_mcc"], fig / "auth_metrics",
                       "Real vs fake — test metrics @ validation threshold", highlight=pick, show=show)
    cost = [c for c in ("gpu_fp16_bs1_ms", "params_M", "train_time_s") if c in df]
    P.plot_metric_bars(df, cost, fig / "auth_cost", "Real vs fake — cost (lower is better)", highlight=pick, show=show)
    if "gpu_fp16_bs1_ms" in df and df.gpu_fp16_bs1_ms.notna().any():
        P.plot_pareto(df, "gpu_fp16_bs1_ms", "val_roc_auc", fig / "auth_pareto", "GPU latency (fp16, batch 1) vs val ROC-AUC",
                      highlight=pick, show=show)

    hists, curves, preds, per_src = {}, {}, {}, {}
    for m in df.model:
        mdir = _mdir(ctx, m, "given")
        if (mdir / "history.csv").exists():
            hists[m] = pd.read_csv(mdir / "history.csv")
        if (mdir / "predictions.csv").exists():
            pr = pd.read_csv(mdir / "predictions.csv")
            t = pr[pr.eval_split == "test"]
            curves[m], preds[m] = (t.label.to_numpy(), t.prob.to_numpy()), t
        ps = load_json(mdir / "metrics.json").get("test_per_source", {})
        per_src[m] = {k: v["accuracy"] for k, v in ps.items()}
    if hists:
        J.table(pd.concat([h.assign(model=m) for m, h in hists.items()], ignore_index=True), "auth_all_histories")
        P.plot_curve_overlay(hists, ["val_loss", "val_roc_auc", "val_f1"], fig / "auth_val_curves",
                             "Validation curves, all models", show=show)
    if curves:
        P.plot_roc_pr(curves, fig / "auth_roc_pr_test", "Test ROC / PR, all models", show=show)
    ps = pd.DataFrame(per_src).T
    if not ps.empty:
        J.table(ps.reset_index(names="model"), "auth_test_accuracy_per_outlet")
        P.plot_group_heatmap(ps, fig / "auth_accuracy_per_outlet", "Test accuracy per outlet (given split)", show=show)
    if pick in preds:
        ref, rows = preds[pick], []
        for m, t in preds.items():
            if m != pick and len(t) == len(ref) and (t.image_id.to_numpy() == ref.image_id.to_numpy()).all():
                rows.append({"model_a": pick, "model_b": m, **M.mcnemar(ref.label.to_numpy(), ref.pred.to_numpy(),
                                                                         t.pred.to_numpy())})
        if rows:
            mc = pd.DataFrame(rows)
            mc["p_holm"] = M.holm(mc.p_value)
            J.table(mc, f"auth_mcnemar_vs_{pick}")
    if "cam_branding_mass" in df and df.cam_branding_mass.notna().any():
        AP.plot_branding_attention(df.dropna(subset=["cam_branding_mass"]), fig / "auth_branding_attention", show)
    pairs = (cfg.get_path("compare.pairs", []) or []) + (cfg.get_path("compare.mask_pairs", []) or [])
    mrows = []
    for a, b in pairs:
        if a in set(df.model) and b in set(df.model):
            ra, rb = df[df.model == a].iloc[0], df[df.model == b].iloc[0]
            for k in ("test_roc_auc", "test_balanced_accuracy", "loso_pooled_auc", "loso_pooled_bal_acc",
                      "cam_branding_mass"):
                if k in df:
                    mrows.append({"model_a": a, "model_b": b, "metric": k, "a": ra.get(k), "b": rb.get(k),
                                  "delta_b_minus_a": rb.get(k) - ra.get(k)})
    if mrows:
        J.table(pd.DataFrame(mrows), "auth_pairwise_effects")
    if len(folds):
        J.table(folds, "loso_folds")
        J.table(pooled, "loso_pooled")
        acc = folds.pivot(index="model", columns="held_out", values="held_accuracy")
        acc.columns = [f"{c} ({folds[folds.held_out == c].held_label.iat[0]})" for c in acc.columns]
        pl = pooled.copy()
        pl["given_test_auc"] = pl.model.map(df.set_index("model").test_roc_auc)
        AP.plot_loso(acc, pl, fig / "auth_loso", show)
    J.json({"suggested": auto_pick, "reason": why, "rule": sel, "preferred": preferred, "highlighted": pick},
           "auth_auto_selection", "tables")
    J.write_index("Phase 3 — A4i photocard authenticity (looks real / fake)")
    if show:
        try:
            from IPython.display import display

            cols = ["model", "type", "view", "params_M", "gpu_fp16_bs1_ms", "val_roc_auc", "test_balanced_accuracy",
                    "test_f1", "test_roc_auc", "cam_branding_mass", "loso_pooled_auc", "loso_pooled_bal_acc"]
            display(board[[c for c in cols if c in board]].round(4))
            if len(pooled):
                display(pooled.round(4))
        except ImportError:
            pass
    return board


def select_auto(df: pd.DataFrame, sel: dict) -> tuple[str, str]:
    """VALIDATION only: models within `tolerance` of the best `metric`; cheapest by `cost`; ties by val log-loss."""
    metric, tol, cost = sel.get("metric", "val_roc_auc"), float(sel.get("tolerance", 0.005)), sel.get("cost", "gpu_fp16_bs1_ms")
    best = df[metric].max()
    pool = df[df[metric] >= best - tol]
    pool = pool.sort_values([c for c in (cost, "val_log_loss") if c in pool], na_position="last")
    pick = pool.iloc[0].model
    return pick, f"{metric} within {tol} of best ({best:.4f}): {', '.join(pool.model)}; lowest {cost} -> {pick}"


# ====================================================================== finalize
def finalize(ctx: Phase3, model: str = "preferred", show: bool = True) -> dict:
    """Freeze the chosen model: a name, "preferred" (config; falls back to auto) or "auto" (validation rule)."""
    df = load_board(ctx)
    if df.empty:
        return {}
    sel = ctx.cfg.get("selection", {}) or {}
    pref = ctx.cfg.get("preferred")
    auto_name, auto_why = select_auto(df, sel)
    if model == "preferred" and pref in set(df.model):
        name, why = pref, f"preferred (config); validation auto-suggestion was {auto_name}: {auto_why}"
    elif model in ("auto", "preferred"):
        name, why = auto_name, auto_why
    else:
        if model not in set(df.model):
            raise ValueError(f"{model!r} not trained; available: {list(df.model)}")
        name, why = model, "manual choice"
    src = _mdir(ctx, name, "given")
    fdir = ensure(ctx.out / "final" / "model")
    for p in fdir.iterdir():
        p.unlink()
    for f in ("best.pt", "head.pt", "head_norm.npz", "model.joblib"):
        if (src / f).exists():
            shutil.copy(src / f, fdir / f)
    rdst = ctx.journal.root / "final" / "model"
    if rdst.exists():
        shutil.rmtree(rdst)
    shutil.copytree(ctx.journal.root / "models" / name, rdst)
    for fp in (ctx.journal.root / "figures").glob("auth_*"):
        ensure(rdst / "comparison")
        shutil.copy(fp, rdst / "comparison" / fp.name)
    spec = _spec(ctx, name)
    summ = df[df.model == name].iloc[0].to_dict()
    chosen = {"model": name, "reason": why, "spec": spec, "threshold": summ.get("threshold"), "summary": summ}
    save_json(chosen, ctx.journal.root / "selection.json")
    save_json(chosen, fdir / "selection.json")
    ctx.journal.table(pd.DataFrame([{k: summ.get(k) for k in BOARD_COLS if k in summ}]), "final_model")
    ctx.logger.info(f"FINAL = {name} ({why})")
    ctx.journal.write_index("Phase 3 — A4i photocard authenticity (looks real / fake)",
                            "Does a news photocard look real or fake (design quality, finishing, editing traces)? "
                            "See NOTES.md for the protocol and caveats; selection.json for the final pick.")
    if show:
        try:
            from IPython.display import Image, Markdown, display

            display(Markdown(f"### Final authenticity model: `{name}`\n\n_{why}_"))
            keys = ["model", "type", "view", "params_M", "gpu_fp16_bs1_ms", "threshold", "test_accuracy",
                    "test_balanced_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
                    "cam_branding_mass", "loso_pooled_auc"]
            display(pd.DataFrame([{k: summ.get(k) for k in keys if k in summ}]).round(4))
            for fig_name in ("history", "confusion", "roc_pr", "calibration", "gradcam", "importance", "errors"):
                p = figure_file(rdst / fig_name)
                if p:
                    display(Image(filename=str(p)))
        except ImportError:
            pass
    return chosen


# ====================================================================== download
def package(ctx: Phase3, include_weights: bool = True) -> dict:
    from ..report.export import package_outputs

    ctx.journal.write_index("Phase 3 — A4i photocard authenticity (looks real / fake)")
    return package_outputs(ctx.out.name, include_weights=include_weights)
