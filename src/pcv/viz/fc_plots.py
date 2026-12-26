"""Phase 4 figures (news fact-checking). House style from pcv.viz.style; multi-panel output via panels.emit.
Bengali text is never drawn (matplotlib cannot shape it): claims and evidence are shown in the HTML gallery."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .panels import Panel, emit
from .style import AXIS, GREY, INK2, SEQ_CMAP, series_color

VERDICT_NAMES = {"supported": "supported", "refuted": "refuted", "nee": "not enough evidence"}
VERDICT_COLORS = {"supported": series_color(2), "refuted": series_color(7), "nee": GREY}


def _hbar_labels(a, y, v, fmt="{:.0%}"):
    for yi, vi in zip(y, v):
        if vi == vi:
            a.text(vi, yi, " " + fmt.format(vi), va="center", fontsize=7, color=INK2)


def plot_claims(claims: pd.DataFrame, out: Path, show=False):
    """Per outlet: share of cards with a usable claim, a parsed date, a QR link; claim language; claim length."""
    g = claims.groupby("source")
    d = pd.DataFrame({"usable claim": g.has_claim.mean(), "date parsed": g.date.apply(lambda s: (s != "").mean()),
                      "QR link": g.qr_url.apply(lambda s: (s != "").mean())})

    def shares(a):
        y = np.arange(len(d))
        h = 0.8 / d.shape[1]
        for j, c in enumerate(d.columns):
            a.barh(y + (j - (d.shape[1] - 1) / 2) * h, d[c], h, color=series_color(j), label=c)
        a.set_yticks(y, d.index)
        a.set_xlim(0, 1.1)
        a.legend(loc="lower right", fontsize=7)
        a.grid(axis="y", visible=False)

    lang = claims[claims.has_claim].groupby(["source", "lang"]).size().unstack(fill_value=0)
    lang = lang.div(lang.sum(1), axis=0)

    def langs(a):
        left = np.zeros(len(lang))
        for j, c in enumerate(lang.columns):
            a.barh(np.arange(len(lang)), lang[c], left=left, color=series_color(j), label=c)
            left += lang[c].to_numpy()
        a.set_yticks(np.arange(len(lang)), lang.index)
        a.set_xlim(0, 1)
        a.legend(loc="lower right", fontsize=7)
        a.grid(axis="y", visible=False)

    def length(a):
        x = claims[claims.has_claim].n_words
        a.hist(x, bins=np.arange(0, max(40, int(x.max() if len(x) else 0) + 2), 2), color=series_color(0))
        a.set_xlabel("words in the claim")
        a.set_ylabel("cards")

    return emit([Panel("coverage", "What OCR gives per outlet", shares, (6, 0.55 * len(d) + 2)),
                 Panel("language", "Claim language", langs, (5, 0.55 * len(lang) + 2)),
                 Panel("length", "Claim length", length, (5, 3.4))], out, "Claims from the phase-2 OCR", show)


def plot_retrieval(backends: pd.DataFrame, domains: pd.DataFrame, cards: pd.DataFrame, out: Path, show=False):
    """backends: backend, queries, ok_rate, mean_hits. domains: domain, kind, hits. cards: flow, max_score,
    date_gap_days, n_passages."""
    def bk(a):
        d = backends.sort_values("ok_rate")
        y = np.arange(len(d))
        a.barh(y, d.ok_rate, color=series_color(0))
        _hbar_labels(a, y, d.ok_rate.to_numpy())
        a.set_yticks(y, [f"{b} ({int(q)} q, {h:.1f} hits)" for b, q, h in zip(d.backend, d.queries, d.mean_hits)])
        a.set_xlim(0, 1.2)
        a.set_xlabel("queries answered")
        a.grid(axis="y", visible=False)

    kinds = {"fact-check": series_color(7), "BD outlet": series_color(0), "other": GREY}

    def dom(a):
        d = domains.head(20).iloc[::-1]
        y = np.arange(len(d))
        a.barh(y, d.hits, color=[kinds.get(k, GREY) for k in d.kind])
        a.set_yticks(y, d.domain)
        for k, c in kinds.items():
            a.barh([], [], color=c, label=k)
        a.legend(loc="lower right", fontsize=7)
        a.set_xlabel("evidence passages")
        a.grid(axis="y", visible=False)

    def rel(a):
        for j, (f, g) in enumerate(cards.groupby("flow")):
            x = g.max_score.dropna()
            if len(x):
                a.hist(x, bins=30, alpha=0.6, color=series_color(j), label=f"{f} (median {x.median():.2f})")
        a.set_xlabel("best passage similarity to the claim")
        a.set_ylabel("cards")
        a.legend(fontsize=7)

    def gap(a):
        x = cards.date_gap_days.dropna().clip(-60, 120)
        if len(x):
            a.hist(x, bins=np.arange(-60, 125, 5), color=series_color(1))
        a.axvline(0, color=AXIS, ls="--", lw=1)
        a.set_xlabel("evidence date - card date (days, clipped)")
        a.set_ylabel("best passages")

    return emit([Panel("backends", "Search backends", bk, (6, 0.45 * len(backends) + 2)),
                 Panel("domains", "Where the evidence comes from (top 20)", dom, (6, 6)),
                 Panel("relevance", "Relevance of the best passage", rel, (5, 3.6)),
                 Panel("date_gap", "Evidence date vs card date", gap, (5, 3.6))], out, "Evidence retrieval", show)


def plot_verdicts(summary: pd.DataFrame, out: Path, title: str, show=False):
    """Stacked verdict shares, one bar per model × evidence set (rows), for one flow."""
    d = summary.copy()
    d["row"] = d.model + "  [" + d.evset + "]"
    d = d.iloc[::-1]

    def draw(a):
        y = np.arange(len(d))
        left = np.zeros(len(d))
        for v in VERDICT_NAMES:
            x = d[f"share_{v}"].to_numpy()
            a.barh(y, x, left=left, color=VERDICT_COLORS[v], label=VERDICT_NAMES[v])
            for yi, li, xi in zip(y, left, x):
                if xi >= 0.07:
                    a.text(li + xi / 2, yi, f"{xi:.0%}", ha="center", va="center", fontsize=7, color="white")
            left += x
        a.set_yticks(y, d.row)
        a.set_xlim(0, 1)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7)
        a.grid(axis="y", visible=False)

    return emit([Panel("shares", title, draw, (8, 0.42 * len(d) + 2))], out, None, show)


def plot_stability(summary: pd.DataFrame, out: Path, show=False):
    """Order agreement (with CI) per model, and agreement vs time per card."""
    d = summary.sort_values("order_agreement")

    def bars(a):
        y = np.arange(len(d))
        err = np.nan_to_num(np.vstack([d.order_agreement - d.order_agreement_lo,
                                       d.order_agreement_hi - d.order_agreement]).astype(float)).clip(0)
        a.barh(y, d.order_agreement, xerr=err, color=series_color(0), ecolor=INK2, capsize=2)
        _hbar_labels(a, y, d.order_agreement.to_numpy())
        a.set_yticks(y, d.model + "  [" + d.evset + "]")
        a.set_xlim(0, 1.15)
        a.set_xlabel("cards with the same verdict in every option order")
        a.grid(axis="y", visible=False)

    def scatter(a):
        for j, (m, g) in enumerate(d.groupby("model", sort=False)):
            a.scatter(g.ms_per_card, g.order_agreement, color=series_color(j), s=30)
            a.annotate(m, (g.ms_per_card.iloc[-1], g.order_agreement.iloc[-1]), fontsize=7, color=INK2,
                       xytext=(4, 2), textcoords="offset points")
        a.set_xlabel("GPU ms per card (all option orders)")
        a.set_ylabel("order agreement")

    return emit([Panel("agreement", "Stability under option order", bars, (7, 0.42 * len(d) + 2)),
                 Panel("speed", "Stability vs speed", scatter, (5.5, 4))], out, "Verdict stability (label-free)", show)


def plot_kappa(K: pd.DataFrame, out: Path, title: str, show=False):
    def heat(a):
        v = K.to_numpy(float)
        a.imshow(v, cmap=SEQ_CMAP, vmin=0, vmax=1)
        a.grid(False)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if v[i, j] == v[i, j]:
                    a.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=8,
                           color="white" if v[i, j] > 0.6 else "#191919")
        a.set_xticks(range(len(K)), K.columns, rotation=30, ha="right")
        a.set_yticks(range(len(K)), K.index)

    n = len(K)
    return emit([Panel("kappa", title, heat, (0.75 * n + 3, 0.6 * n + 2))], out, None, show)


def plot_by_card_label(d: pd.DataFrame, out: Path, show=False):
    """Verdict shares for real vs forged CARDS (descriptive: the card label is not the news label)."""
    d = d.copy()
    d["row"] = d.model + "  " + np.where(d.is_fake == 1, "forged card", "real card")
    d = d.iloc[::-1]

    def draw(a):
        y = np.arange(len(d))
        left = np.zeros(len(d))
        for v in VERDICT_NAMES:
            x = d[v].to_numpy()
            a.barh(y, x, left=left, color=VERDICT_COLORS[v], label=VERDICT_NAMES[v])
            left += x
        a.set_yticks(y, d.row)
        a.set_xlim(0, 1)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7)
        a.grid(axis="y", visible=False)

    return emit([Panel("by_label", "Verdicts on real vs forged cards (descriptive, not accuracy)", draw,
                       (8, 0.36 * len(d) + 2))], out, None, show)


def plot_verdict_cards(items: list[dict], out: Path, title: str, show=False, per_row: int = 4):
    """Photo grid of cards with their verdicts (JPEG). items: {image (PIL), verdict, p (dict verdict -> prob),
    stable (bool), outlet, card_label}. The verdict is a coloured band over the card; captions are English only
    (Bengali cannot be shaped by matplotlib: read the claims in the HTML gallery)."""
    from .plots import CELL
    from .style import PLOT_LOCK, plt, save

    if not items:
        return None
    rows = int(np.ceil(len(items) / per_row))
    with PLOT_LOCK:
        fig, ax = plt.subplots(rows, per_row, figsize=(per_row * CELL, rows * (CELL + 0.75) + 0.5), squeeze=False)
        for k, a in enumerate(ax.ravel()):
            a.axis("off")
            if k >= len(items):
                continue
            it = items[k]
            v = it["verdict"]
            col = VERDICT_COLORS.get(v, GREY)
            a.imshow(it["image"])
            a.axis("on")  # spines drawn as a coloured frame; no ticks or grid
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(True)
                s.set_edgecolor(col)
                s.set_linewidth(3)
            a.text(0.5, 1.0, f"{VERDICT_NAMES.get(v, v).upper()}  {it['p'].get(v, float('nan')):.2f}",
                   transform=a.transAxes, ha="center", va="bottom", fontsize=9, fontweight="bold", color="white",
                   bbox=dict(boxstyle="square,pad=0.3", facecolor=col, edgecolor=col))
            p = it["p"]
            a.text(0.5, -0.02, f"S {p.get('supported', 0):.2f} · R {p.get('refuted', 0):.2f} · NEE {p.get('nee', 0):.2f}"
                               f"{'' if it.get('stable', True) else '  (order-unstable)'}\n"
                               f"{it.get('outlet', '')} · card: {it.get('card_label', '')}",
                   transform=a.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
        fig.suptitle(title, fontweight="bold", fontsize=12)
        fig.tight_layout()
        return save(fig, out, show, pdf=False, photo=True)
