"""Object-detection evaluation, identical for every detector backend (COCO protocol, numpy only).

    m   = match(gt, pred, image_ids, n_cls)            # per-detection TP flags at IoU .50:.05:.95
    res = evaluate(m, class_names, thresholds)          # AP / AP50 / AP75 / per class / op-point P,R,F1
    thr = best_f1_thresholds(m_val)                     # per-class confidence thresholds, chosen on VAL
    bs  = bootstrap(ms, B)                              # image-level bootstrap (paired across models)
    cm  = confusion(gt, pred, image_ids, n_cls, thr)    # (C+1)x(C+1), last index = background

Matching follows pycocotools: detections sorted by score (top ``max_det`` per image and class) are
greedily matched to the best still-unmatched ground truth with IoU >= t; for an area range, ground
truth outside the range is "ignored" (matching it is neither TP nor FP) and unmatched detections
outside the range are ignored. AP = mean of the interpolated precision at 101 recall points.
Boxes are in PIXELS (IoU is not invariant to the per-axis normalisation of non-square images).

gt   columns: image_id, cls, x1, y1, x2, y2
pred columns: image_id, cls, score, x1, y1, x2, y2
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
REC_GRID = np.linspace(0, 1, 101)
AREA_RNG = {"all": (0.0, 1e12), "small": (0.0, 32.0 ** 2), "medium": (32.0 ** 2, 96.0 ** 2), "large": (96.0 ** 2, 1e12)}


def _nm(x, axis=None):
    """nanmean without 'Mean of empty slice' warnings (classes absent from a split are NaN by design)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)


@dataclass
class Matches:
    n_cls: int
    image_ids: list
    area: str
    ngt: np.ndarray                                   # (I, C) non-ignored GT per image and class
    score: list = field(default_factory=list)         # per class (P,) sorted descending
    tp: list = field(default_factory=list)            # per class (P, T) bool
    ign: list = field(default_factory=list)           # per class (P, T) bool
    img: list = field(default_factory=list)           # per class (P,) image index
    iou: list = field(default_factory=list)           # per class (P,) IoU of the IoU=.5 match (0 if FP)


def _boxes(df: pd.DataFrame) -> np.ndarray:
    return df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)


def match(gt: pd.DataFrame, pred: pd.DataFrame, image_ids, n_cls: int, area: str = "all",
          max_det: int = 100) -> Matches:
    ids = list(image_ids)
    pos = {k: i for i, k in enumerate(ids)}
    lo, hi = AREA_RNG[area]
    gt = gt[gt.image_id.isin(pos)]
    pred = pred[pred.image_id.isin(pos)]
    gtg = {k: g for k, g in gt.groupby(["image_id", "cls"])}
    prg = {k: g for k, g in pred.groupby(["image_id", "cls"])}
    T = len(IOU_THRS)
    ngt = np.zeros((len(ids), n_cls), dtype=np.int64)
    acc = {c: {"score": [], "tp": [], "ign": [], "img": [], "iou": []} for c in range(n_cls)}
    for key in set(gtg) | set(prg):
        iid, c = key
        c = int(c)
        if not 0 <= c < n_cls:
            continue
        i = pos[iid]
        g = gtg.get(key)
        if g is not None:
            gb = _boxes(g)
            garea = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
            gig = (garea < lo) | (garea > hi)
            order = np.argsort(gig, kind="stable")  # non-ignored ground truth first (COCO)
            gb, gig = gb[order], gig[order]
            ngt[i, c] = int((~gig).sum())
        else:
            gb, gig = np.zeros((0, 4)), np.zeros(0, bool)
        d = prg.get(key)
        if d is None or not len(d):
            continue
        d = d.sort_values("score", ascending=False, kind="mergesort").head(max_det)
        db = _boxes(d)
        nd, ng = len(db), len(gb)
        tp = np.zeros((nd, T), bool)
        dig = np.zeros((nd, T), bool)
        best = np.zeros(nd)
        if ng:
            ious = iou_matrix(db, gb)
            for t, thr in enumerate(IOU_THRS):
                gm = np.zeros(ng, bool)
                for di in range(nd):
                    iou_b, m = min(thr, 1 - 1e-10), -1
                    for gi in range(ng):
                        if gm[gi]:
                            continue
                        if m > -1 and not gig[m] and gig[gi]:
                            break
                        if ious[di, gi] < iou_b:
                            continue
                        iou_b, m = ious[di, gi], gi
                    if m == -1:
                        continue
                    gm[m] = True
                    tp[di, t] = True
                    dig[di, t] = gig[m]
                    if t == 0:
                        best[di] = ious[di, m]
                    if gm.all():
                        break
        darea = (db[:, 2] - db[:, 0]) * (db[:, 3] - db[:, 1])
        dig |= (~tp) & ((darea < lo) | (darea > hi))[:, None]
        a = acc[c]
        a["score"].append(d.score.to_numpy(dtype=float))
        a["tp"].append(tp)
        a["ign"].append(dig)
        a["img"].append(np.full(nd, i))
        a["iou"].append(best)
    m = Matches(n_cls, ids, area, ngt)
    for c in range(n_cls):
        a = acc[c]
        if a["score"]:
            s = np.concatenate(a["score"])
            o = np.argsort(-s, kind="mergesort")
            m.score.append(s[o])
            m.tp.append(np.concatenate(a["tp"])[o])
            m.ign.append(np.concatenate(a["ign"])[o])
            m.img.append(np.concatenate(a["img"])[o])
            m.iou.append(np.concatenate(a["iou"])[o])
        else:
            m.score.append(np.zeros(0))
            m.tp.append(np.zeros((0, T), bool))
            m.ign.append(np.zeros((0, T), bool))
            m.img.append(np.zeros(0, int))
            m.iou.append(np.zeros(0))
    return m


# ---------------------------------------------------------------- AP
def _ap(tp: np.ndarray, ign: np.ndarray, w: np.ndarray | None, npos: float) -> float:
    """Interpolated AP (101 recall points) for one class and one IoU threshold; w = per-detection weights."""
    if npos <= 0:
        return np.nan
    if len(tp) == 0:
        return 0.0
    keep = ~ign
    ww = keep.astype(float) if w is None else keep * w
    tpc = np.cumsum(tp * ww)
    fpc = np.cumsum((~tp) * ww)
    rc = tpc / npos
    pr = tpc / np.maximum(tpc + fpc, 1e-12)
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    idx = np.searchsorted(rc, REC_GRID, side="left")
    q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
    return float(q.mean())


def ap_table(m: Matches, weights: np.ndarray | None = None) -> np.ndarray:
    """(C, T) AP; weights = per-image multiplicity (bootstrap), None = 1."""
    T = len(IOU_THRS)
    out = np.full((m.n_cls, T), np.nan)
    for c in range(m.n_cls):
        npos = float(m.ngt[:, c].sum() if weights is None else (m.ngt[:, c] * weights).sum())
        w = None if weights is None else weights[m.img[c]]
        for t in range(T):
            out[c, t] = _ap(m.tp[c][:, t], m.ign[c][:, t], w, npos)
    return out


def pr_curve(m: Matches, c: int, t: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Interpolated precision at REC_GRID (for plots)."""
    npos = m.ngt[:, c].sum()
    if npos == 0 or len(m.tp[c]) == 0:
        return REC_GRID, np.zeros_like(REC_GRID)
    keep = ~m.ign[c][:, t]
    tp = m.tp[c][keep, t]
    tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
    rc, pr = tpc / npos, tpc / np.maximum(tpc + fpc, 1)
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    idx = np.searchsorted(rc, REC_GRID, side="left")
    return REC_GRID, np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)


# ---------------------------------------------------------------- operating point
def prf_at(m: Matches, c: int, thr: float, t: int = 0) -> tuple[int, int, int]:
    """(TP, FP, FN) for class c when keeping detections with score >= thr, at IoU threshold index t."""
    sel = (m.score[c] >= thr) & ~m.ign[c][:, t]
    tp = int((m.tp[c][sel, t]).sum())
    fp = int(sel.sum() - tp)
    return tp, fp, int(m.ngt[:, c].sum() - tp)


def f1_curve(m: Matches, c: int, grid=None, t: int = 0):
    grid = np.linspace(0, 1, 101) if grid is None else grid
    keep = ~m.ign[c][:, t]
    s, tp = m.score[c][keep], m.tp[c][keep, t]
    npos = m.ngt[:, c].sum()
    tpc = np.concatenate([[0], np.cumsum(tp)])
    k = np.searchsorted(-s, -grid, side="right")  # number of detections with score >= g
    tps = tpc[k]
    p = tps / np.maximum(k, 1)
    r = tps / max(npos, 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return grid, p, r, f1


def best_f1_thresholds(m: Matches, default: float = 0.25, t: int = 0) -> dict[int, float]:
    """Per class: the confidence that maximises F1 at IoU 0.5 (use on VALIDATION matches)."""
    out = {}
    for c in range(m.n_cls):
        keep = ~m.ign[c][:, t]
        s, tp = m.score[c][keep], m.tp[c][keep, t]
        npos = m.ngt[:, c].sum()
        if npos == 0 or len(s) == 0:
            out[c] = default
            continue
        tpc = np.cumsum(tp)
        k = np.arange(1, len(s) + 1)
        f1 = 2 * tpc / (k + npos)
        j = int(np.argmax(f1))
        out[c] = float(s[j])
    return out


# ---------------------------------------------------------------- summary
def evaluate(m_all: Matches, class_names, thresholds: dict | None = None, m_by_area: dict | None = None,
             rare_min_gt: int = 20, common=None) -> dict:
    """-> {"summary": {...}, "per_class": DataFrame}.
    common: fixed boolean class mask for map_common (same classes on every split / model); default
    = classes with >= rare_min_gt instances in this evaluation."""
    ap = ap_table(m_all)
    names = list(class_names)
    pc = pd.DataFrame({"class": names, "n_gt": m_all.ngt.sum(0), "n_images": (m_all.ngt > 0).sum(0),
                       "ap": _nm(ap, 1), "ap50": ap[:, 0], "ap75": ap[:, 5]})
    pc.loc[pc.n_gt == 0, "ap"] = np.nan
    for area, mm in (m_by_area or {}).items():
        a = ap_table(mm)
        pc[f"ap_{area}"] = np.where(mm.ngt.sum(0) > 0, _nm(a, 1), np.nan)
        pc[f"n_gt_{area}"] = mm.ngt.sum(0)
    tot = np.zeros(3, int)
    if thresholds is not None:
        rows = []
        for c in range(m_all.n_cls):
            tp, fp, fn = prf_at(m_all, c, thresholds.get(c, 0.25))
            tot += (tp, fp, fn)
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            rows.append((thresholds.get(c, 0.25), p, r, 2 * p * r / max(p + r, 1e-12), tp, fp, fn))
        op = pd.DataFrame(rows, columns=["conf_thr", "precision", "recall", "f1", "tp", "fp", "fn"])
        pc = pd.concat([pc, op], axis=1)
        pc.loc[pc.n_gt == 0, ["precision", "recall", "f1"]] = np.nan
    valid = pc.n_gt > 0
    common = (pc.n_gt >= rare_min_gt) if common is None else (pd.Series(np.asarray(common, bool)) & valid)
    s = {"map": float(pc.ap[valid].mean()), "map50": float(pc.ap50[valid].mean()),
         "map75": float(pc.ap75[valid].mean()),
         "map_common": float(pc.ap[common].mean()) if common.any() else np.nan,
         "map50_common": float(pc.ap50[common].mean()) if common.any() else np.nan,
         "n_classes_common": int(common.sum()),
         "n_classes_evaluated": int(valid.sum()), "n_images": len(m_all.image_ids), "n_gt": int(pc.n_gt.sum())}
    for area in (m_by_area or {}):
        col = pc[f"ap_{area}"]
        s[f"map_{area}"] = float(col.mean()) if col.notna().any() else np.nan
    if thresholds is not None:
        tp, fp, fn = tot
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        s.update({"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
                  "macro_f1": float(pc.f1[valid].mean())})
    tpi = np.concatenate([m_all.iou[c][m_all.tp[c][:, 0] & ~m_all.ign[c][:, 0]] for c in range(m_all.n_cls)])
    s["mean_iou_tp50"] = float(tpi.mean()) if len(tpi) else np.nan
    return {"summary": s, "per_class": pc}


def per_image_errors(m: Matches, thresholds: dict) -> pd.DataFrame:
    """Per image: TP / FP / FN at the operating point (IoU .5) -> worst images for galleries."""
    n = len(m.image_ids)
    tp, fp = np.zeros(n, int), np.zeros(n, int)
    for c in range(m.n_cls):
        sel = (m.score[c] >= thresholds.get(c, 0.25)) & ~m.ign[c][:, 0]
        np.add.at(tp, m.img[c][sel & m.tp[c][:, 0]], 1)
        np.add.at(fp, m.img[c][sel & ~m.tp[c][:, 0]], 1)
    fn = m.ngt.sum(1) - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return pd.DataFrame({"image_id": m.image_ids, "tp": tp, "fp": fp, "fn": fn, "f1": f1})


# ---------------------------------------------------------------- bootstrap
def bootstrap(ms: dict[str, Matches], B: int = 500, seed: int = 0, common=None) -> dict[str, dict]:
    """Image-level bootstrap with the SAME resamples for every model (paired).
    -> {model: {"map": (B,), "map50": (B,), "map_common": (B,), "ap_class": (B, C)}}
    "map" averages the classes present in each resample, so a class with very few instances drops in and out
    and skews its distribution; "map_common" (fixed class mask `common`) is the stable quantity."""
    if not ms:
        return {}
    first = next(iter(ms.values()))
    n = len(first.image_ids)
    rng = np.random.default_rng(seed)
    cm = np.ones(first.n_cls, bool) if common is None else np.asarray(common, bool)
    out = {k: {"map": np.zeros(B), "map50": np.zeros(B), "map_common": np.zeros(B), "ap_class": np.zeros((B, first.n_cls))}
           for k in ms}
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, m in ms.items():
            ap = ap_table(m, w)
            apc = _nm(ap, 1)
            out[k]["map"][b] = _nm(apc)
            out[k]["map50"][b] = _nm(ap[:, 0])
            out[k]["map_common"][b] = _nm(apc[cm])
            out[k]["ap_class"][b] = apc
    return out


def ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    return float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))


# ---------------------------------------------------------------- confusion
def confusion(gt: pd.DataFrame, pred: pd.DataFrame, image_ids, n_cls: int, thresholds: dict,
              iou_thr: float = 0.45) -> np.ndarray:
    """Rows = true class (index C = background / missed), cols = predicted class (index C = nothing predicted).
    Class-agnostic greedy matching by IoU (Ultralytics-style) at the operating point."""
    M = np.zeros((n_cls + 1, n_cls + 1), dtype=np.int64)
    ids = set(image_ids)
    thr = pred.cls.map(lambda c: thresholds.get(int(c), 0.25)).to_numpy() if len(pred) else np.zeros(0)
    pred = pred[(pred.score.to_numpy() >= thr) & pred.image_id.isin(ids)] if len(pred) else pred
    gtg = {k: g for k, g in gt[gt.image_id.isin(ids)].groupby("image_id")}
    prg = {k: g for k, g in pred.groupby("image_id")}
    for iid in ids:
        g, p = gtg.get(iid), prg.get(iid)
        gc = g.cls.to_numpy(int) if g is not None else np.zeros(0, int)
        pc = p.cls.to_numpy(int) if p is not None else np.zeros(0, int)
        if not len(pc):
            np.add.at(M, (gc, np.full(len(gc), n_cls)), 1)
            continue
        if not len(gc):
            np.add.at(M, (np.full(len(pc), n_cls), pc), 1)
            continue
        ious = iou_matrix(_boxes(p), _boxes(g))
        pi, gi = np.nonzero(ious >= iou_thr)
        order = np.argsort(-ious[pi, gi], kind="mergesort")
        used_p, used_g = set(), set()
        for k in order:
            a, b = pi[k], gi[k]
            if a in used_p or b in used_g:
                continue
            used_p.add(a)
            used_g.add(b)
            M[gc[b], pc[a]] += 1
        for b in range(len(gc)):
            if b not in used_g:
                M[gc[b], n_cls] += 1
        for a in range(len(pc)):
            if a not in used_p:
                M[n_cls, pc[a]] += 1
    return M
