"""Label-free measures for phase 4 (no news-truth labels exist before the final stage).

What they show: how often each model decides at all (not-enough-evidence rate), how stable its decision is (same verdict
under every option order; same verdict with / without fact-check sites; same verdict for OCR vs rewritten claim), how
much models agree with each other (Cohen's kappa), and how confident they are. None of these is accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.slm import VERDICTS

KEYS = ["model", "flow", "evset"]


def boot_ci(x, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or n <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(1) / np.log(p.shape[1])


def verdict_summary(v: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """One row per (model, flow, evidence set)."""
    rows = []
    for (m, f, e), g in v.groupby(KEYS, sort=False):
        P = g[["p_supported", "p_refuted", "p_nee"]].to_numpy(float)
        scored = g[g.scored.astype(bool)]
        agree = scored.order_agree.astype(float).to_numpy()
        lo, hi = boot_ci(agree, n_boot)
        r = {"model": m, "flow": f, "evset": e, "n_cards": len(g), "n_scored": len(scored),
             "no_evidence_rate": float((~g.scored.astype(bool)).mean())}
        for vv in VERDICTS:
            r[f"share_{vv}"] = float((g.verdict == vv).mean())
        r.update({"order_agreement": float(agree.mean()) if len(agree) else float("nan"),
                  "order_agreement_lo": lo, "order_agreement_hi": hi,
                  "first_letter_share": float(scored.first_letter_share.mean()) if len(scored) else float("nan"),
                  "mean_confidence": float(P[g.scored.astype(bool).to_numpy()].max(1).mean()) if len(scored) else float("nan"),
                  "mean_entropy": float(entropy(P[g.scored.astype(bool).to_numpy()]).mean()) if len(scored) else float("nan"),
                  "ms_per_card": float(scored.ms.mean()) if len(scored) and "ms" in scored else float("nan")})
        rows.append(r)
    return pd.DataFrame(rows)


def change_rate(v: pd.DataFrame, col: str, a: str, b: str, by=("model",), fixed: dict | None = None) -> pd.DataFrame:
    """Share of cards whose verdict differs between col == a and col == b (same model, other keys fixed)."""
    d = v
    for k, val in (fixed or {}).items():
        d = d[d[k] == val]
    pa = d[d[col] == a].set_index(list(by) + ["image_id"]).verdict
    pb = d[d[col] == b].set_index(list(by) + ["image_id"]).verdict
    j = pd.concat([pa.rename("a"), pb.rename("b")], axis=1, join="inner")
    if j.empty:
        return pd.DataFrame(columns=list(by) + ["n", "change_rate"])
    j["changed"] = j.a != j.b
    out = j.groupby(level=list(range(len(by)))).changed.agg(["size", "mean"]).reset_index()
    return out.rename(columns={"size": "n", "mean": "change_rate"})


def transitions(v: pd.DataFrame, col: str, a: str, b: str, model: str, fixed: dict | None = None) -> pd.DataFrame:
    d = v[v.model == model]
    for k, val in (fixed or {}).items():
        d = d[d[k] == val]
    j = pd.concat([d[d[col] == a].set_index("image_id").verdict.rename(a),
                   d[d[col] == b].set_index("image_id").verdict.rename(b)], axis=1, join="inner")
    return pd.crosstab(j[a], j[b]).reindex(index=list(VERDICTS), columns=list(VERDICTS), fill_value=0)


def kappa_matrix(v: pd.DataFrame, flow: str, evset: str) -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score

    d = (v[(v.flow == flow) & (v.evset == evset)].drop_duplicates(["image_id", "model"])
         .pivot(index="image_id", columns="model", values="verdict"))
    ms = list(d.columns)
    K = pd.DataFrame(np.eye(len(ms)), index=ms, columns=ms)
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            ok = d[[a, b]].dropna()
            k = cohen_kappa_score(ok[a], ok[b], labels=list(VERDICTS)) if len(ok) > 1 else np.nan
            K.loc[a, b] = K.loc[b, a] = k
    return K


def by_card_label(v: pd.DataFrame) -> pd.DataFrame:
    """Verdict shares split by the CARD label is_fake. Descriptive only: is_fake says whether the card is forged, not
    whether its news is true, so this is not an accuracy."""
    g = v.groupby(KEYS + ["is_fake"]).verdict.value_counts(normalize=True).unstack(fill_value=0)
    return g.reindex(columns=list(VERDICTS), fill_value=0).reset_index()
