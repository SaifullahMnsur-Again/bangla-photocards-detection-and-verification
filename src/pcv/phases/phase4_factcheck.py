"""PHASE 4 — A4ii: is the NEWS in the photocard true? (web evidence + small language models)

Notebook flow (each step is one call):

    ctx = p4.prepare(cfg)            # phase-2 OCR -> claims (cleaned title, date, QR link), dataset figures
    p4.rewrite(ctx)                  # SLM flow: OCR clean-up + search queries + English translation (cached)
    p4.retrieve(ctx)                 # web / news / fact-check search, page fetching, passage ranking (cached)
    p4.run_models(ctx)               # every SLM judges every claim: supported / refuted / not enough evidence
    board = p4.compare(ctx)          # label-free measures: decision rate, stability, agreement, speed
    p4.finalize(ctx, model="preferred")
    p4.package(ctx)

Flows compared: query flow (ocr = cleaned OCR headline; slm = SLM-rewritten claim and queries) × evidence set (all;
no_factcheck = fact-checking sites removed) × model. There are no news-truth labels before the final stage of the
project, so nothing here is an accuracy: the board reports how often a model decides, how stable and consistent its
decisions are, how models agree, and what it costs. is_fake (the CARD label) is only used descriptively.
Everything is cached (searches, pages, rewrites, verdict rows): a re-run resumes and adds only what is missing.
"""
from __future__ import annotations

import base64
import difflib
import html
import io
import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Cfg, save_config
from ..data import claims as CL
from ..data import retrieval as R
from ..eval import factcheck as FE
from ..models import slm as S
from ..paths import OUTPUT_DIR, RESEARCH_DIR, ensure
from ..report.journal import Journal
from ..utils import get_logger, load_json, save_json, seed_everything
from ..viz import fc_plots as FP

TITLE = "Phase 4 — A4ii news fact-checking (web evidence + small language models)"
QUICK_TEST = {"data.debug_fraction": 0.15, "eval.bootstrap": 100, "finalize.explain_n": 6}
SOCIAL = ["facebook.com", "fb.com", "youtube.com", "youtu.be", "x.com", "twitter.com", "instagram.com", "tiktok.com",
          "t.me", "linkedin.com", "pinterest.com"]


@dataclass
class Phase4:
    cfg: Cfg
    claims: pd.DataFrame
    out: Path
    journal: Journal
    logger: object
    devices: list
    evidence: pd.DataFrame | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def flows(self) -> list[str]:
        fl = list(self.cfg.get("query_flows", ["ocr", "slm"]))
        if not self.cfg.get_path("rewrite.enabled", True) and "slm" in fl:
            fl.remove("slm")
        return fl

    @property
    def evsets(self) -> list[str]:
        return list((self.cfg.get("evidence_sets") or {"all": {}}).keys())

    def main(self) -> tuple[str, str]:
        f = self.cfg.get_path("compare.main_flow", "slm")
        e = self.cfg.get_path("compare.main_evset", "all")
        return (f if f in self.flows else self.flows[0]), (e if e in self.evsets else self.evsets[0])

    def domain_kind(self, d: str) -> str:
        if R.domain_in(d, self.cfg.get_path("domains.factcheck", [])):
            return "fact-check"
        if R.domain_in(d, self.cfg.get_path("domains.bd_news", [])):
            return "BD outlet"
        return "other"


def _devices() -> list[str]:
    try:
        import torch

        n = torch.cuda.device_count()
        return [f"cuda:{i}" for i in range(n)] if n else ["cpu"]
    except ImportError:
        return ["cpu"]


def _show(df: pd.DataFrame):
    try:
        from IPython.display import display

        display(df)
    except ImportError:
        print(df.to_string())


# ====================================================================== prepare
def prepare(cfg: Cfg) -> Phase4:
    name = cfg.get("phase_name", "phase4_factcheck")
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
    log = get_logger("pcv.phase4", out / "run.log")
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

    cards = _load_cards(cfg, log)
    splits = list(cfg.get_path("data.splits", ["test"]))
    cards = cards[cards.split.isin(splits)].reset_index(drop=True)
    if debug:
        frac = float(cfg.data.debug_fraction)
        cards = (cards.groupby("source", group_keys=False).apply(lambda g: g.sample(max(1, int(round(len(g) * frac))),
                                                                                      random_state=seed))
                 .reset_index(drop=True))
        log.info(f"DEBUG subset: {len(cards)} cards")
    claims = CL.build_claims(cards, int(cfg.get_path("claim.min_words", 3)), int(cfg.get_path("claim.context_words", 40)))
    claims.to_csv(out / "claims.csv", index=False, encoding="utf-8")
    devices = _devices()
    log.info(f"{len(claims)} cards from splits {splits}: {int(claims.has_claim.sum())} with a usable claim, "
             f"{int((claims.date != '').sum())} with a parsed date, {int((claims.qr_url != '').sum())} with a QR link; "
             f"devices {devices}")

    g = claims.groupby("source")
    tab = pd.DataFrame({"cards": g.size(), "usable_claim": g.has_claim.mean(), "date_parsed": g.date.apply(lambda s: (s != "").mean()),
                        "qr_link": g.qr_url.apply(lambda s: (s != "").mean()), "bengali": g.lang.apply(lambda s: (s == "bn").mean()),
                        "english": g.lang.apply(lambda s: (s == "en").mean()), "median_words": g.n_words.median()}).reset_index()
    J.table(tab, "fc_claims_by_outlet", "dataset")
    J.table(claims[["image_id", "split", "source", "is_fake", "lang", "n_words", "date", "date_precision", "has_claim"]],
            "fc_claims", "dataset")
    FP.plot_claims(claims, J.path("dataset", "fc_claims"), show)
    _show(tab.round(3))

    J.note("Task and data",
           f"Question: is the NEWS in a photocard true? Input: the phase-2 part extraction (RT-DETR-l + EasyOCR, "
           f"outputs/phase2_detection/parts/cards.csv) for splits {splits}. The claim is the cleaned OCR headline "
           "(speaker prefixed for quote cards; body text when no headline was read); the card date is parsed from the "
           "date part (Bengali or English) and the QR code's link is kept. OCR spelling is not corrected by rules: "
           "that is the 'slm' query flow, so its effect is measured. Cards whose headline has fewer than "
           f"{cfg.get_path('claim.min_words', 3)} words have no usable claim and get no verdict.")
    J.note("Evaluation without labels",
           "No news-truth labels exist before the final stage of the project (no hand-made ground truth). is_fake labels "
           "the CARD (forged or not), not the news it carries: a forged card can carry a true headline and a real card "
           "a false one. Phase 4 therefore reports verdicts and label-free measures only: decision rate (share not "
           "'not enough evidence'), stability under the order of the answer options, sensitivity to removing "
           "fact-checking sites and to rewriting the claim, agreement between models (Cohen's kappa), confidence, and "
           "cost. Verdicts split by is_fake are shown as a description, never as accuracy. Accuracy is measured at the "
           "final stage on the ground-truth set.")
    return Phase4(cfg, claims, out, J, log, devices)


def _load_cards(cfg: Cfg, log) -> pd.DataFrame:
    """phase-2 cards.csv: the data.phase2_cards hint, any cards.csv among the inputs (any depth), a cards.csv
    inside an attached zip (e.g. phase2_detection_parts.zip of the phase-2 notebook output), or a local run."""
    import zipfile

    from ..paths import INPUT_DIR, find_input

    def read(p: Path) -> pd.DataFrame:
        c = pd.read_csv(p, encoding="utf-8", keep_default_na=False)
        log.info(f"phase-2 cards: {p} ({len(c)} cards)")
        return c

    hint = cfg.get_path("data.phase2_cards", "phase2_detection/parts")
    hp = Path(str(hint))
    if hp.suffix == ".csv" and hp.is_file():
        return read(hp)
    try:
        return read(find_input(["cards.csv"], hint=hint) / "cards.csv")
    except FileNotFoundError:
        pass
    found = sorted(INPUT_DIR.rglob("cards.csv"), key=lambda p: ("phase2_detection" not in p.as_posix(), len(p.parts)))
    if found:
        return read(found[0])
    for z in sorted(INPUT_DIR.rglob("*.zip"), key=lambda p: "phase2" not in p.name):
        try:
            with zipfile.ZipFile(z) as zf:
                names = [n for n in zf.namelist() if n.endswith("/cards.csv") or n == "cards.csv"]
                names.sort(key=lambda n: "phase2_detection/parts/" not in n)
                if names:
                    dest = ensure(OUTPUT_DIR / "phase4_factcheck" / "inputs") / "cards.csv"
                    dest.write_bytes(zf.read(names[0]))
                    log.info(f"phase-2 cards extracted from {z}!{names[0]}")
                    return read(dest)
        except (zipfile.BadZipFile, OSError) as e:
            log.info(f"skip {z}: {e}")
    local = OUTPUT_DIR / "phase2_detection" / "parts" / "cards.csv"
    if local.exists():
        return read(local)
    attached = sorted(p.name for p in INPUT_DIR.iterdir()) if INPUT_DIR.is_dir() else []
    raise FileNotFoundError(
        f"phase-2 cards.csv not found (no cards.csv and no zip containing one under {INPUT_DIR}; attached inputs: "
        f"{attached}). Attach the phase-2 notebook output (Add Input -> Your Work -> the phase-2 notebook) or a "
        "dataset with cards.csv, or set data.phase2_cards to the file.")


def _parallel(ctx: Phase4, items: list, work, n_dev: int | None = None) -> None:
    """work(device, items_chunk) on every device in parallel (round-robin chunks)."""
    devs = ctx.devices[: (n_dev or len(ctx.devices))]
    chunks = [items[i::len(devs)] for i in range(len(devs))]
    th = [threading.Thread(target=work, args=(d, c), daemon=True) for d, c in zip(devs, chunks) if c]
    for t in th:
        t.start()
    for t in th:
        t.join()


def _spec(ctx: Phase4, name: str) -> dict:
    for m in ctx.cfg.get("models", []):
        if m["name"] == name:
            return {**dict(ctx.cfg.get("model_defaults", {}) or {}), **dict(m)}
    raise KeyError(f"model {name!r} not in config.models")


# ====================================================================== rewrite (SLM flow)
def rewrite(ctx: Phase4, show: bool = True) -> pd.DataFrame | None:
    """OCR clean-up + search queries + English translation by one SLM (cached per card)."""
    if "slm" not in ctx.flows:
        ctx.logger.info("[rewrite] slm flow disabled — skipped")
        return None
    rc = ctx.cfg.get("rewrite", {}) or {}
    spec = _spec(ctx, rc.get("model", "qwen2_5_3b"))
    path = ctx.out / "rewrite" / f"{spec['name']}.csv"
    ensure(path.parent)
    done = pd.read_csv(path, encoding="utf-8", keep_default_na=False) if path.exists() else pd.DataFrame(
        columns=["image_id"])
    todo = [r for r in ctx.claims[ctx.claims.has_claim].itertuples(index=False) if r.image_id not in set(done.image_id)]
    ctx.logger.info(f"[rewrite] {spec['name']}: {len(done)} cached, {len(todo)} to rewrite")
    rows, lock = [], threading.Lock()

    def flush():
        with lock:
            if rows:
                pd.concat([pd.read_csv(path, encoding="utf-8", keep_default_na=False) if path.exists() else
                           pd.DataFrame(), pd.DataFrame(rows)]).to_csv(path, index=False, encoding="utf-8")
                rows.clear()

    def work(device, items):
        try:
            slm = S.SLM(spec, device)
        except Exception as e:
            ctx.logger.error(f"[rewrite] {spec['name']} could not be loaded on {device}: {e!r}")
            return
        for i, r in enumerate(items, 1):
            t0 = time.perf_counter()
            raw = ""
            try:
                raw = slm.generate(slm.render("You correct OCR text of Bangladeshi news photocards.",
                                              S.rewrite_prompt(r.title, r.context, r.speaker, r.date)),
                                   int(rc.get("max_new_tokens", 220)))
            except Exception as e:
                raw = f"ERROR {e!r}"
            d = S.parse_rewrite(raw)
            with lock:
                rows.append({"image_id": r.image_id, "raw": raw, "parsed": bool(d.get("claim")),
                             "claim_slm": d.get("claim", ""), "queries_slm": json.dumps(d.get("queries", []), ensure_ascii=False),
                             "claim_en": d.get("claim_en", ""), "ms": (time.perf_counter() - t0) * 1e3})
            if i % 25 == 0:
                flush()
                ctx.logger.info(f"[rewrite] {device}: {i}/{len(items)}")
        slm.close()

    if todo:
        _parallel(ctx, todo, work)
        flush()
    rw = pd.read_csv(path, encoding="utf-8", keep_default_na=False) if path.exists() else pd.DataFrame()
    if rw.empty:
        ctx.logger.warning("[rewrite] no rewrites — the slm flow falls back to the OCR claim")
        return None
    rw = rw.drop_duplicates("image_id", keep="last")
    c = ctx.claims.drop(columns=[x for x in ("claim_slm", "queries_slm", "claim_en") if x in ctx.claims])
    c = c.merge(rw[["image_id", "parsed", "claim_slm", "queries_slm", "claim_en"]], on="image_id", how="left")
    c["parsed"] = c.parsed.fillna(False).astype(bool)
    c["claim_slm"] = np.where(c.parsed & c.claim_slm.fillna("").astype(str).str.len().gt(0), c.claim_slm, c.claim)
    c["queries_slm"] = c.queries_slm.fillna("[]")
    c["claim_en"] = c.claim_en.fillna("")
    c["edit_similarity"] = [difflib.SequenceMatcher(None, a, b).ratio() if a and b else np.nan
                            for a, b in zip(c.claim, c.claim_slm)]
    ctx.claims = c
    c.to_csv(ctx.out / "claims.csv", index=False, encoding="utf-8")
    h = c[c.has_claim]
    st = pd.DataFrame([{"model": spec["name"], "cards": len(h), "parsed_rate": float(h.parsed.mean()),
                        "median_similarity_to_ocr": float(h.edit_similarity.median()),
                        "share_changed": float((h.edit_similarity < 0.999).mean()),
                        "ms_per_card": float(rw.ms.mean())}])
    ctx.journal.table(st, "fc_rewrite_summary")
    ctx.journal.note("Query flows",
                     f"ocr: the cleaned OCR claim is the search query (first {ctx.cfg.get_path('search.query_words', 12)} "
                     f"words). slm: {spec['name']} rewrites the OCR headline as one clear claim in the same language "
                     "(fixing obvious OCR errors, adding nothing), writes two search queries and an English translation "
                     "(used for GDELT); the rewritten claim is also what the verdict models judge in this flow. "
                     "tables/fc_rewrite_summary: how often the JSON answer parsed and how much the claim changed "
                     "(character similarity to the OCR text).")
    if show:
        _show(st.round(3))
    return st


# ====================================================================== retrieval
def _queries(ctx: Phase4, r, flow: str) -> list[str]:
    nw = int(ctx.cfg.get_path("search.query_words", 12))
    cut = lambda s: " ".join(str(s).split()[:nw])  # noqa: E731
    base = f"{r.speaker} {r.title}" if r.speaker else r.title
    if flow == "ocr":
        return [cut(base)] if base.strip() else []
    qs = []
    try:
        qs = [cut(q) for q in json.loads(getattr(r, "queries_slm", "[]") or "[]") if str(q).strip()]
    except Exception:
        pass
    qs = qs or [cut(getattr(r, "claim_slm", "") or base)]
    return list(dict.fromkeys(q for q in qs if q))[: int(ctx.cfg.get_path("search.max_queries", 2))]


def retrieve(ctx: Phase4, show: bool = True) -> pd.DataFrame:
    cfg, log = ctx.cfg, ctx.logger
    sc = cfg.get("search", {}) or {}
    bcfg = {k: dict(v or {}) for k, v in (sc.get("backends") or {}).items()}
    on = [b for b, v in bcfg.items() if v.get("enabled", True)]
    cache_s, cache_p = R.DiskCache(ctx.out / "cache" / "search"), R.DiskCache(ctx.out / "cache" / "pages")
    n = int(sc.get("max_results", 8))
    fc_sites = list(bcfg.get("factcheck", {}).get("sites") or cfg.get_path("domains.factcheck", [])[:3])

    # 1. search jobs per card and flow
    jobs, link = [], []  # link: (image_id, flow, job)
    c = ctx.claims[ctx.claims.has_claim]
    for r in c.itertuples(index=False):
        for flow in ctx.flows:
            qs = _queries(ctx, r, flow)
            gn = bcfg.get("gnews", {})
            after, before = R.date_window(r.date, int(gn.get("days_before", 7)), int(gn.get("days_after", 60)))
            for qi, q in enumerate(qs):
                for b in ("ddg_text", "ddg_news", "gnews", "news_sites"):
                    if b in on:
                        p = {"after": after, "before": before} if b in ("gnews", "news_sites") else {}
                        jobs.append(j := {"backend": b, "query": q, "params": p, "n": n})
                        link.append((r.image_id, flow, j))
                if qi == 0 and "factcheck" in on:
                    for s in fc_sites:
                        jobs.append(j := {"backend": "factcheck", "query": f"{q} site:{s}", "params": {}, "n": max(3, n // 2)})
                        link.append((r.image_id, flow, j))
            if "gdelt" in on and flow == "slm" and getattr(r, "claim_en", ""):
                jobs.append(j := {"backend": "gdelt", "query": r.claim_en, "params": {"after": after, "before": before}, "n": n})
                link.append((r.image_id, flow, j))
    res = R.run_searches(jobs, cache_s, bcfg, log.info, int(sc.get("retries", 3)),
                         int(sc.get("max_consecutive_failures", 25)), int(sc.get("workers", 6)))

    hits = []
    for img, flow, j in link:
        rr = res.get(R.job_key(j), {})
        for rank, h in enumerate(rr.get("hits", []) or [], 1):
            url = h.get("url", "")
            dom = R.domain_of(h.get("outlet_url") or url) if j["backend"] in ("gnews", "news_sites") else R.domain_of(url)
            hits.append({"image_id": img, "flow": flow, "backend": j["backend"], "query": j["query"], "rank": rank,
                         "title": h.get("title", ""), "url": url, "snippet": h.get("snippet", ""), "date": h.get("date", ""),
                         "outlet": h.get("outlet", ""), "domain": dom})
    hits = pd.DataFrame(hits, columns=["image_id", "flow", "backend", "query", "rank", "title", "url", "snippet", "date",
                                       "outlet", "domain"])
    hits.to_csv(ctx.out / "search_hits.csv", index=False, encoding="utf-8")
    bk = []
    for b in on:
        ks = {R.job_key(j) for j in jobs if j["backend"] == b}
        rs = [res.get(k, {}) for k in ks]
        okr = [r for r in rs if "hits" in r]
        bk.append({"backend": b, "queries": len(ks), "ok_rate": len(okr) / max(len(ks), 1),
                   "mean_hits": float(np.mean([len(r["hits"]) for r in okr])) if okr else 0.0,
                   "errors": len(rs) - len(okr)})
    bk = pd.DataFrame(bk)
    ctx.journal.table(bk, "fc_search_backends")
    log.info("search backends:\n" + bk.to_string(index=False))

    # 2. fetch: top web hits per card+flow, plus the card's QR link
    fc = cfg.get("fetch", {}) or {}
    skip = list(fc.get("skip_domains", SOCIAL))
    per = int(fc.get("max_pages", 6))
    web = hits[hits.backend.isin(R.FETCHABLE) & hits.url.str.startswith("http")]
    web = web[~web.domain.apply(lambda d: R.domain_in(d, skip))]
    to_fetch = web.sort_values(["image_id", "flow", "rank"]).drop_duplicates(["image_id", "flow", "url"]).groupby(
        ["image_id", "flow"]).head(per)
    qr = c[c.qr_url.str.startswith("http")]
    pages = R.fetch_pages(list(to_fetch.url) + list(qr.qr_url), cache_p, log.info, int(fc.get("workers", 16)),
                          float(fc.get("timeout", 15)))
    okp = {u: p for u, p in pages.items() if p.get("text") or p.get("title")}
    log.info(f"[fetch] {len(okp)}/{len(pages)} pages with text")

    # 3. passages: search snippets / headlines + article windows + QR page
    ec = cfg.get("evidence", {}) or {}
    pw, pmax = int(ec.get("passage_words", 80)), int(ec.get("max_passages_per_page", 12))
    rows = []
    for (img, flow), g in hits.groupby(["image_id", "flow"]):
        for h in g.drop_duplicates("url").itertuples(index=False):
            t = " — ".join(x for x in (h.title.strip(), h.snippet.strip()) if x)
            if t:
                rows.append({"image_id": img, "flow": flow, "origin": "headline" if not h.snippet else "snippet",
                             "url": h.url, "domain": h.domain, "date": h.date, "text": t})
        for h in to_fetch[(to_fetch.image_id == img) & (to_fetch.flow == flow)].itertuples(index=False):
            p = okp.get(h.url)
            if p:
                d = p.get("date") or h.date
                for t in R.passages(p.get("text", ""), pw, 20, pmax):
                    rows.append({"image_id": img, "flow": flow, "origin": "page", "url": h.url, "domain": h.domain,
                                 "date": d, "text": t})
    for r in qr.itertuples(index=False):
        p = okp.get(r.qr_url)
        if not p:
            continue
        for flow in ctx.flows:
            body = ([p.get("title", "")] if p.get("title") else []) + R.passages(p.get("text", ""), pw, 20, pmax)
            for t in body:
                rows.append({"image_id": r.image_id, "flow": flow, "origin": "qr", "url": r.qr_url,
                             "domain": R.domain_of(p.get("final_url") or r.qr_url), "date": p.get("date", ""), "text": t})
    P = pd.DataFrame(rows, columns=["image_id", "flow", "origin", "url", "domain", "date", "text"])
    P = P[P.text.str.split().str.len() >= 3].drop_duplicates(["image_id", "flow", "text"]).reset_index(drop=True)
    P["kind"] = P.domain.map(ctx.domain_kind)
    log.info(f"[evidence] {len(P)} candidate passages for {P.image_id.nunique()} cards")

    # 4. rank passages against the claim with a multilingual embedder
    emb = S.Embedder(ec.get("embedder", "intfloat/multilingual-e5-base"), ctx.devices[0],
                     int(ec.get("embed_max_len", 256)))
    uniq = list(dict.fromkeys(P.text))
    t0 = time.time()
    V = emb.encode(uniq, "passage", int(ec.get("embed_batch", 64)))
    vid = {t: i for i, t in enumerate(uniq)}
    claim_txt = {}
    for r in c.itertuples(index=False):
        for flow in ctx.flows:
            claim_txt[(r.image_id, flow)] = (getattr(r, "claim_slm", "") or r.claim) if flow == "slm" else r.claim
    keys = list(claim_txt)
    Q = emb.encode([claim_txt[k] for k in keys], "query", int(ec.get("embed_batch", 64)))
    qid = {k: i for i, k in enumerate(keys)}
    P["score"] = [float(V[vid[t]] @ Q[qid[(i, f)]]) if (i, f) in qid else np.nan
                  for t, i, f in zip(P.text, P.image_id, P.flow)]
    # QR check: does the page behind the card's QR code report the same headline?
    qrows = []
    for r in qr.itertuples(index=False):
        p = pages.get(r.qr_url, {})
        t = p.get("title", "")
        s = float(emb.encode([t], "passage")[0] @ Q[qid[(r.image_id, ctx.flows[0])]]) if t else np.nan
        qrows.append({"image_id": r.image_id, "source": r.source, "is_fake": r.is_fake, "qr_url": r.qr_url,
                      "fetched": bool(t), "qr_domain": R.domain_of(p.get("final_url") or r.qr_url),
                      "title_similarity": s})
    emb.close()
    log.info(f"[evidence] embedded {len(uniq)} passages in {time.time() - t0:.0f} s")
    P.to_csv(ctx.out / "passages.csv", index=False, encoding="utf-8")

    # 5. evidence sets: top-k per card, flow and set (at most `per_url` passages from one page)
    k, per_url = int(ec.get("top_k", 5)), int(ec.get("per_url", 2))
    ev = []
    for name, spec in (cfg.get("evidence_sets") or {"all": {}}).items():
        excl = set((spec or {}).get("exclude", []) or [])
        d = P[~P.kind.isin({"fact-check"} if "factcheck" in excl else set())]
        d = d.sort_values("score", ascending=False).groupby(["image_id", "flow", "url"]).head(per_url)
        d = d.groupby(["image_id", "flow"]).head(k).copy()
        d["evset"] = name
        d["rank"] = d.groupby(["image_id", "flow"]).cumcount() + 1
        ev.append(d)
    E = pd.concat(ev, ignore_index=True) if ev else P.iloc[:0]
    E.to_csv(ctx.out / "evidence.csv", index=False, encoding="utf-8")
    ctx.evidence = E

    # 6. retrieval statistics
    m = c.set_index("image_id")
    best = E[E["rank"] == 1].copy()
    best["card_date"] = best.image_id.map(m.date)
    ta = pd.to_datetime(best.date.fillna("").astype(str), errors="coerce")  # "" -> NaT
    tb = pd.to_datetime(best.card_date.fillna("").astype(str), errors="coerce")
    best["date_gap_days"] = (ta - tb).dt.days
    cards_st = []
    for flow in ctx.flows:
        for es in ctx.evsets:
            e = E[(E.flow == flow) & (E.evset == es)]
            g = e.groupby("image_id")
            cards_st.append({"flow": flow, "evset": es, "cards": len(c), "with_evidence": g.ngroups / max(len(c), 1),
                             "median_best_score": float(g.score.max().median()) if len(e) else np.nan,
                             "with_factcheck_passage": float(g.kind.apply(lambda s: (s == "fact-check").any()).sum() / max(len(c), 1)),
                             "with_bd_outlet_passage": float(g.kind.apply(lambda s: (s == "BD outlet").any()).sum() / max(len(c), 1)),
                             "with_qr_passage": float(g.origin.apply(lambda s: (s == "qr").any()).sum() / max(len(c), 1))})
    cards_st = pd.DataFrame(cards_st)
    ctx.journal.table(cards_st, "fc_retrieval_summary")
    main_f, _ = ctx.main()
    dom = (E[(E.evset == "all") & (E.flow == main_f)] if "all" in ctx.evsets else E).groupby(["domain", "kind"]).size()
    dom = dom.rename("hits").reset_index().sort_values("hits", ascending=False)
    ctx.journal.table(dom.head(60), "fc_evidence_domains")
    if qrows:
        qd = pd.DataFrame(qrows)
        ctx.journal.table(qd, "fc_qr_check", "tables")
        ctx.journal.table(qd.groupby("source").agg(cards=("image_id", "size"), fetched=("fetched", "mean"),
                                                   median_similarity=("title_similarity", "median")).reset_index(),
                          "fc_qr_check_by_outlet")
    bs = best[best.evset == (ctx.evsets[0])].groupby(["image_id", "flow"]).agg(max_score=("score", "max"),
                                                                             date_gap_days=("date_gap_days", "first")).reset_index()
    FP.plot_retrieval(bk, dom, bs, ctx.journal.path("figures", "fc_retrieval"), show)
    ctx.journal.note("Evidence retrieval",
                     f"Backends: {', '.join(on)} (no API keys). ddg_* = the `ddgs` metasearch library (web / news); gnews "
                     "= Google News RSS (headline, outlet, date; links are not fetched), restricted to "
                     f"{bcfg.get('gnews', {}).get('days_before', 7)} days before .. {bcfg.get('gnews', {}).get('days_after', 60)} "
                     "days after the card date when it was parsed; news_sites = the same restricted to Bangladeshi outlet "
                     "sites; factcheck = web search restricted to each fact-checking site. The top "
                     f"{per} web results per card and flow and the card's own QR link are fetched and their article text "
                     f"extracted (trafilatura); social-media pages are skipped. Article text is cut into ~{pw}-word windows. "
                     f"Every passage (headline, snippet, article window) is scored against the claim with "
                     f"{ec.get('embedder', 'intfloat/multilingual-e5-base')} (cosine); the top {k} passages, at most "
                     f"{per_url} per page, are the evidence. Evidence sets: " +
                     "; ".join(f"{n}: excludes {', '.join((s or {}).get('exclude', []) or ['nothing'])}"
                               for n, s in (cfg.get("evidence_sets") or {}).items()) +
                     ". QR check (tables/fc_qr_check): the page behind the card's QR code is fetched and its headline "
                     "compared with the claim — forged cards are known to carry QR codes that lead to unrelated genuine "
                     "reports. All searches and pages are cached in outputs/<phase>/cache.")
    if show:
        _show(cards_st.round(3))
    return E


def _load_evidence(ctx: Phase4) -> pd.DataFrame:
    if ctx.evidence is None:
        p = ctx.out / "evidence.csv"
        if not p.exists():
            raise FileNotFoundError("run p4.retrieve(ctx) first")
        ctx.evidence = pd.read_csv(p, encoding="utf-8", keep_default_na=False)
        ctx.evidence["score"] = pd.to_numeric(ctx.evidence.score, errors="coerce")
    return ctx.evidence


# ====================================================================== verdict models
def model_specs(ctx: Phase4) -> list[dict]:
    only = ctx.cfg.get("run_models")
    out = []
    for m in ctx.cfg.get("models", []):
        s = _spec(ctx, m["name"])
        if s.get("enabled", True) and (not only or s["name"] in only):
            out.append(s)
    return sorted(out, key=lambda s: -float(s.get("params_B", 0)))  # heavy first: both GPUs finish together


def _mdir(ctx: Phase4, name: str) -> Path:
    return ensure(ctx.out / "models" / name)


def run_models(ctx: Phase4, show: bool = True) -> None:
    E = _load_evidence(ctx)
    ev = {k: g.sort_values("rank").to_dict("records") for k, g in E.groupby(["image_id", "flow", "evset"])}
    vc = ctx.cfg.get("verdict", {}) or {}
    n_orders, budget = int(vc.get("orders", 3)), int(vc.get("evidence_tokens", 1500))
    c = ctx.claims[ctx.claims.has_claim]
    tasks = [(r.image_id, f, e, ((getattr(r, "claim_slm", "") or r.claim) if f == "slm" else r.claim), r.date)
             for r in c.itertuples(index=False) for f in ctx.flows for e in ctx.evsets]
    queue = list(model_specs(ctx))
    qlock = threading.Lock()
    force = bool(ctx.cfg.get("force", False))
    ctx.logger.info(f"[verdict] {len(queue)} models × {len(tasks)} (card, flow, evidence set) items, "
                    f"{n_orders} option orders each, on {ctx.devices}")

    def one(spec, device):
        d = _mdir(ctx, spec["name"])
        vp = d / "verdicts.csv"
        if force and vp.exists():
            vp.unlink()
        old = pd.read_csv(vp, encoding="utf-8", keep_default_na=False) if vp.exists() else pd.DataFrame()
        have = set(zip(old.image_id, old.flow, old.evset)) if len(old) else set()
        todo = [t for t in tasks if t[:3] not in have]
        if not todo:
            ctx.logger.info(f"[verdict] {spec['name']}: all {len(tasks)} items cached")
            return
        t0 = time.time()
        try:
            import torch

            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            slm = S.SLM(spec, device)
        except Exception as e:
            ctx.logger.error(f"[verdict] {spec['name']} failed to load on {device}: {e!r}")
            save_json({"model": spec["name"], "hf_id": spec.get("hf_id"), "error": repr(e)}, d / "error.json")
            return
        load_s = time.time() - t0
        (d / "error.json").unlink(missing_ok=True)
        ctx.logger.info(f"[verdict] {spec['name']} on {device}: {slm.params_B:.2f} B params ({slm.loader}, "
                        f"{'chat' if slm.chat else 'base'} prompt), loaded in {load_s:.0f} s; {len(todo)} items")
        rows, nerr = [], 0

        def save_rows():
            if rows:
                cur = pd.read_csv(vp, encoding="utf-8", keep_default_na=False) if vp.exists() else pd.DataFrame()
                pd.concat([cur, pd.DataFrame(rows)]).to_csv(vp, index=False, encoding="utf-8")
                rows.clear()

        for i, (img, flow, es, claim, date) in enumerate(todo, 1):
            e = ev.get((img, flow, es), [])
            base = {"image_id": img, "flow": flow, "evset": es}
            if not e:
                rows.append({**base, "scored": False, "verdict": "nee", "p_supported": 0.0, "p_refuted": 0.0, "p_nee": 1.0,
                             "order_picks": "", "order_agree": True, "first_letter_share": np.nan, "n_evidence_used": 0,
                             "ms": np.nan})
            else:
                try:
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(device)
                    t1 = time.perf_counter()
                    r = S.score_verdict(slm, claim, date, e, n_orders, budget)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(device)
                    rows.append({**base, "scored": True, **r, "ms": (time.perf_counter() - t1) * 1e3})
                except Exception as ex:
                    nerr += 1
                    if nerr <= 3:
                        ctx.logger.warning(f"[verdict] {spec['name']} {img}: {ex!r}")
                    if nerr >= 25 and nerr == i:
                        ctx.logger.error(f"[verdict] {spec['name']}: every item fails — stopped")
                        break
            if i % 100 == 0:
                save_rows()
                ctx.logger.info(f"[verdict] {spec['name']}: {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
        save_rows()
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.startswith("cuda") else np.nan
        prev = load_json(d / "metrics.json") if (d / "metrics.json").exists() else {}
        save_json({**prev, "model": spec["name"], "hf_id": spec.get("hf_id"), "params_B": slm.params_B,
                   "loader": slm.loader, "prompt": "chat" if slm.chat else "base", "load_s": load_s, "peak_gb": peak,
                   "errors": nerr, "reference": bool(spec.get("reference", False)), "device": device}, d / "metrics.json")
        slm.close()
        if vc.get("delete_weights", True) and spec["name"] != ctx.cfg.get_path("rewrite.model"):
            S.delete_weights(spec["hf_id"])  # disk: the weights are not needed again (except the rewriter's)
        ctx.logger.info(f"[verdict] {spec['name']} done in {(time.time() - t0) / 60:.1f} min ({nerr} errors)")

    def worker(device):
        while True:
            with qlock:
                if not queue:
                    return
                spec = queue.pop(0)
            try:
                one(spec, device)
            except Exception as e:  # never let one model stop the others
                ctx.logger.error(f"[verdict] {spec['name']} crashed: {e!r}")
                save_json({"model": spec["name"], "error": repr(e)}, _mdir(ctx, spec["name"]) / "error.json")
            S.free_gpu()

    th = [threading.Thread(target=worker, args=(dv,), daemon=True) for dv in ctx.devices]
    for t in th:
        t.start()
    for t in th:
        t.join()


def load_verdicts(ctx: Phase4) -> pd.DataFrame:
    vs = []
    for d in sorted((ctx.out / "models").glob("*/verdicts.csv")):
        v = pd.read_csv(d, encoding="utf-8", keep_default_na=False)
        v["model"] = d.parent.name
        vs.append(v)
    if not vs:
        return pd.DataFrame()
    v = pd.concat(vs, ignore_index=True)
    keep = set(ctx.claims[ctx.claims.has_claim].image_id)
    v = v[v.image_id.isin(keep) & v.flow.isin(ctx.flows) & v.evset.isin(ctx.evsets)]
    v = v.drop_duplicates(["model", "image_id", "flow", "evset"], keep="last")
    for col in ("p_supported", "p_refuted", "p_nee", "first_letter_share", "ms"):
        v[col] = pd.to_numeric(v[col], errors="coerce")
    for col in ("scored", "order_agree"):
        v[col] = v[col].astype(str).str.lower().isin(["true", "1"])
    m = ctx.claims.set_index("image_id")
    v["is_fake"] = v.image_id.map(m.is_fake).astype(int)
    v["source"] = v.image_id.map(m.source)
    return v.reset_index(drop=True)


# ====================================================================== compare
BOARD_COLS = ["model", "flow", "evset", "params_B", "n_cards", "no_evidence_rate", "share_supported", "share_refuted",
              "share_nee", "order_agreement", "order_agreement_lo", "order_agreement_hi", "first_letter_share",
              "mean_confidence", "mean_entropy", "ms_per_card", "peak_gb", "reference"]


def compare(ctx: Phase4, show: bool = True) -> pd.DataFrame:
    v = load_verdicts(ctx)
    if v.empty:
        ctx.logger.warning("[compare] no verdicts yet")
        return v
    J = ctx.journal
    summ = FE.verdict_summary(v, int(ctx.cfg.get_path("eval.bootstrap", 1000)))
    meta = {}
    for d in (ctx.out / "models").glob("*/metrics.json"):
        meta[d.parent.name] = load_json(d)
    for k in ("params_B", "peak_gb", "reference"):
        summ[k] = summ.model.map(lambda m: meta.get(m, {}).get(k))
    summ = summ[[c for c in BOARD_COLS if c in summ]]
    J.table(summ, "fc_leaderboard")
    errs = [load_json(p) for p in (ctx.out / "models").glob("*/error.json")]
    if errs:
        J.table(pd.DataFrame(errs), "fc_failed_models")
        ctx.logger.warning("models that failed: " + ", ".join(e["model"] for e in errs))
    mf, me = ctx.main()
    sens = []
    if len(ctx.evsets) > 1:
        a, b = ctx.evsets[0], ctx.evsets[1]
        for f in ctx.flows:
            x = FE.change_rate(v, "evset", a, b, fixed={"flow": f})
            x["comparison"], x["flow"] = f"{a} vs {b}", f
            sens.append(x)
    if len(ctx.flows) > 1:
        x = FE.change_rate(v, "flow", ctx.flows[0], ctx.flows[1], fixed={"evset": me})
        x["comparison"], x["evset"] = f"{ctx.flows[0]} vs {ctx.flows[1]}", me
        sens.append(x)
    if sens:
        J.table(pd.concat(sens, ignore_index=True), "fc_sensitivity")
        if len(ctx.evsets) > 1:
            fav = summ.sort_values("order_agreement", ascending=False).model.iloc[0]
            J.table(FE.transitions(v, "evset", ctx.evsets[0], ctx.evsets[1], fav, {"flow": mf}).reset_index(),
                    f"fc_transitions_{fav}")
    K = FE.kappa_matrix(v, mf, me)
    J.table(K.reset_index().rename(columns={"index": "model"}), "fc_kappa")
    bl = FE.by_card_label(v)
    J.table(bl, "fc_verdicts_by_card_label")
    for f in ctx.flows:
        FP.plot_verdicts(summ[summ.flow == f], J.path("figures", f"fc_verdicts_{f}"),
                         f"Verdicts per model and evidence set (query flow: {f})", show)
    FP.plot_stability(summ[summ.flow == mf], J.path("figures", "fc_stability"), show)
    if len(K) > 1:
        FP.plot_kappa(K, J.path("figures", "fc_kappa"), f"Agreement between models (Cohen's kappa; {mf}, {me})", show)
    FP.plot_by_card_label(bl[(bl.flow == mf) & (bl.evset == me)], J.path("figures", "fc_verdicts_by_card_label"), show)
    J.note("Verdicts and label-free measures",
           "Each model reads the claim, the card date and the ranked evidence (within a token budget) and chooses "
           "SUPPORTED / REFUTED / NOT ENOUGH EVIDENCE. The answer is scored, not generated: the next-token probability "
           f"of each option letter, averaged over {ctx.cfg.get_path('verdict.orders', 3)} rotated option orders (this "
           "cancels letter-position bias). Cards without evidence get NOT ENOUGH EVIDENCE without a model call. "
           "Board (tables/fc_leaderboard): verdict shares; order_agreement = share of cards with the same top verdict in "
           "every order (95 % bootstrap CI) — a stability measure; first_letter_share = how often the first-listed option "
           "wins (0.33 = no position bias); confidence / normalised entropy of the averaged probabilities; GPU ms per "
           "card. tables/fc_sensitivity: verdict change rate when fact-checking sites are removed and when the claim is "
           "rewritten. tables/fc_kappa: agreement between models. None of these is accuracy.")
    if show:
        _show(summ.round(3))
    return summ


def select_auto(summ: pd.DataFrame, flow: str, evset: str, tol: float = 0.01) -> tuple[str, str]:
    d = summ[(summ.flow == flow) & (summ.evset == evset) & ~summ.reference.fillna(False).astype(bool)]
    if d.empty:
        d = summ
    best = d.order_agreement.max()
    near = d[d.order_agreement >= best - tol].sort_values("ms_per_card")
    m = near.model.iloc[0]
    return m, (f"label-free rule: highest order agreement ({best:.3f}) on flow {flow} / evidence {evset}, fastest "
               f"within {tol}; reference models excluded. Replace by accuracy once ground truth exists.")


# ====================================================================== finalize
def finalize(ctx: Phase4, model: str = "preferred", show: bool = True) -> dict:
    summ = compare(ctx, show=False)
    if summ.empty:
        return {}
    mf, me = ctx.main()
    pref = ctx.cfg.get("preferred")
    auto_name, auto_why = select_auto(summ, mf, me)
    if model == "preferred" and pref in set(summ.model):
        name, why = pref, f"preferred (config); label-free suggestion was {auto_name}"
    elif model in ("auto", "preferred"):
        name, why = auto_name, auto_why
    else:
        if model not in set(summ.model):
            raise ValueError(f"{model!r} has no verdicts; available: {sorted(set(summ.model))}")
        name, why = model, "manual choice"
    v = load_verdicts(ctx)
    fv = v[(v.model == name) & (v.flow == mf) & (v.evset == me)].copy()
    E = _load_evidence(ctx)
    top = E[(E.flow == mf) & (E.evset == me)].sort_values("rank").groupby("image_id")
    fv["evidence_urls"] = fv.image_id.map(top.url.apply(lambda s: " ".join(dict.fromkeys(s))))
    c = ctx.claims.set_index("image_id")
    fv["claim"] = fv.image_id.map(c.claim_slm if (mf == "slm" and "claim_slm" in c) else c.claim)
    fdir = ensure(ctx.out / "final")
    fv.to_csv(fdir / "verdicts.csv", index=False, encoding="utf-8")
    ctx.journal.table(fv.drop(columns=["claim"]), "final_verdicts", "final")
    expl = _explain(ctx, name, fv, mf, me)
    row = summ[(summ.model == name) & (summ.flow == mf) & (summ.evset == me)]
    chosen = {"model": name, "flow": mf, "evset": me, "reason": why, "spec": _spec(ctx, name),
              "summary": row.iloc[0].to_dict() if len(row) else {}}
    save_json(chosen, ctx.journal.root / "selection.json")
    save_json(chosen, fdir / "selection.json")
    root = _image_root(ctx)
    style, cards = _gallery(ctx, fv, expl, ctx.journal.path("final", "gallery.html"), root)
    ctx.logger.info(f"FINAL = {name} ({why})")
    ctx.journal.write_index(TITLE, "Is the news in a photocard true? Verdicts from web evidence and small language "
                                   "models; label-free measures only (no news-truth labels before the final stage). "
                                   "See NOTES.md; selection.json for the chosen configuration; final/gallery.html to "
                                   "read claims, evidence and verdicts.")
    if show:
        try:
            from IPython.display import Markdown, display

            display(Markdown(f"### Chosen fact-checking configuration: `{name}` · flow `{mf}` · evidence `{me}`\n\n_{why}_"))
            _show(row.round(3))
            _show(fv.verdict.value_counts().rename("cards").to_frame())
        except ImportError:
            pass
    _verdict_grid(ctx, fv, root, name, show)
    n_inline = int(ctx.cfg.get_path("finalize.show_n", 8))
    if show and n_inline > 0 and cards:
        try:
            from IPython.display import HTML, display

            display(HTML(f"<div class='pcvg'>{style}<h3>Cards with claim, evidence and verdict (first {min(n_inline, len(cards))}"
                         f" of {len(cards)}; all in research/{ctx.out.name}/final/gallery.html)</h3>"
                         + "".join(cards[:n_inline]) + "</div>"))
        except ImportError:
            pass
    return chosen


def _explain(ctx: Phase4, name: str, fv: pd.DataFrame, flow: str, evset: str) -> dict:
    """Short generated explanations for a sample of cards (stratified by verdict), for reading only."""
    n = int(ctx.cfg.get_path("finalize.explain_n", 40))
    d = fv[fv.scored]
    if n <= 0 or d.empty:
        return {}
    pick = d.groupby("verdict", group_keys=False).apply(lambda g: g.sample(min(len(g), max(1, n // 3)), random_state=0))
    E = _load_evidence(ctx)
    ev = {k: g.sort_values("rank").to_dict("records") for k, g in E[(E.flow == flow) & (E.evset == evset)].groupby("image_id")}
    out = {}
    try:
        slm = S.SLM(_spec(ctx, name), ctx.devices[0])
    except Exception as e:
        ctx.logger.warning(f"[explain] {name} could not be loaded: {e!r}")
        return {}
    budget = int(ctx.cfg.get_path("verdict.evidence_tokens", 1500))
    for r in pick.itertuples(index=False):
        block = S.evidence_block(ev.get(r.image_id, []), budget, slm.n_tokens)
        claim = r.claim
        body = f"Claim: {claim}\n\nEvidence:\n{block}"
        try:
            out[r.image_id] = slm.generate(slm.render(S.SYSTEM, S.EXPLAIN_USER.format(body=body, verdict=r.verdict.upper())),
                                           120)
        except Exception as e:
            out[r.image_id] = f"(failed: {e!r})"
    slm.close()
    save_json(out, ensure(ctx.out / "final") / "explanations.json")
    return out


def _thumb(path: Path, side: int = 320) -> str:
    try:
        from PIL import Image

        im = Image.open(path).convert("RGB")
        im.thumbnail((side, side))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    except Exception:
        return ""


def _image_root(ctx: Phase4):
    """classification-detection-dataset-v1 root (card images), or None when it is not attached."""
    try:
        from ..data import detection as DD

        return DD.resolve_det_root(ctx.cfg.data)
    except Exception as e:
        ctx.logger.warning(f"card images not found (attach classification-detection-dataset-v1): {e}")
        return None


def _card_path(root, split: str, img: str) -> Path | None:
    if root is None:
        return None
    for sp in (split, "train", "val", "test"):
        p = Path(root) / sp / "images" / img
        if p.exists():
            return p
    return None


def _gallery(ctx: Phase4, fv: pd.DataFrame, expl: dict, out: Path, root=None) -> tuple[str, list[str]]:
    """HTML page (browser renders Bengali): card, OCR text, claim, evidence, verdict probabilities, explanation.
    Returns (page head, per-card HTML blocks) so the notebook can show the first cards inline."""
    n = int(ctx.cfg.get_path("finalize.gallery_n", 60))
    pick = list(expl) + [i for i in fv.image_id if i not in expl]
    pick = pick[:n]
    E = _load_evidence(ctx)
    mf, me = ctx.main()
    c = ctx.claims.set_index("image_id")
    v = fv.set_index("image_id")
    esc = html.escape
    style = ("<style>.pcvg{font-family:sans-serif;max-width:1100px}.pcvg .card{display:flex;gap:16px;"
             "border-bottom:1px solid #ddd;padding:12px 0}.pcvg img{width:300px;height:auto}.pcvg .ev{font-size:13px;"
             "color:#333}.pcvg .v{font-weight:bold;padding:2px 6px;color:white;display:inline-block}</style>")
    vcol = {"supported": "#00b894", "refuted": "#ec4647", "nee": "#9c9c9c"}
    cards = []
    parts = ["<html><head><meta charset='utf-8'><title>Phase 4 gallery</title>" + style + "</head>"
             "<body class='pcvg' style='margin:auto'>",
             f"<h1>Phase 4 — verdicts ({esc(str(v.index.size))} cards; flow {esc(mf)}, evidence {esc(me)})</h1>",
             "<p>Verdicts come from web evidence only; the card label (real / forged card) is shown for orientation "
             "and is not the truth of the news.</p>"]
    for img in pick:
        r, x = c.loc[img], v.loc[img]
        cp = _card_path(root, r.split, img)
        src = _thumb(cp) if cp is not None else ""
        evs = E[(E.image_id == img) & (E.flow == mf) & (E.evset == me)].sort_values("rank")
        evh = "".join(f"<li>[{int(e['rank'])}] <b>{esc(e.domain)}</b> {esc(str(e.date))} ({e.kind}, {e.origin}, "
                      f"{float(e.score):.2f}) — {esc(str(e.text)[:400])} <a href='{esc(e.url)}'>link</a></li>"
                      for _, e in evs.iterrows())
        cards.append(
            f"<div class='card'><div>{'<img src=' + chr(39) + src + chr(39) + '>' if src else ''}<br>{esc(img)}<br>"
            f"outlet: {esc(str(r.source))} · card label: {'forged' if int(r.is_fake) else 'real'}</div><div>"
            f"<p><b>OCR headline:</b> {esc(str(r.title_ocr))}<br><b>claim ({esc(mf)}):</b> {esc(str(x.claim))}<br>"
            f"<b>date:</b> {esc(str(r.date_ocr))} → {esc(str(r.date))} · <b>QR:</b> {esc(str(r.qr_url))}</p>"
            f"<p><span class='v' style='background:{vcol.get(str(x.verdict), '#9c9c9c')}'>verdict: "
            f"{esc(str(x.verdict))}</span> (supported {x.p_supported:.2f}, refuted {x.p_refuted:.2f}, "
            f"not enough evidence {x.p_nee:.2f}; same in every option order: {bool(x.order_agree)})</p>"
            + (f"<p><i>{esc(expl[img])}</i></p>" if img in expl else "") +
            f"<ol class='ev'>{evh or '<li>no evidence found</li>'}</ol></div></div>")
    Path(out).write_text("".join(parts + cards + ["</body></html>"]), encoding="utf-8")
    return style, cards


def _verdict_grid(ctx: Phase4, fv: pd.DataFrame, root, name: str, show: bool) -> None:
    """JPEG photo grid of cards with their verdicts: up to finalize.grid_per_verdict cards per verdict (most
    confident first), one grid per verdict and one with all verdicts together (final/verdict_cards*.jpg)."""
    k = int(ctx.cfg.get_path("finalize.grid_per_verdict", 4))
    if k <= 0 or root is None:
        return
    from ..data.detection import load_rgb

    c = ctx.claims.set_index("image_id")
    d = fv[fv.scored].copy() if "scored" in fv else fv.copy()
    d["p_top"] = [getattr(r, f"p_{r.verdict}", np.nan) for r in d.itertuples(index=False)]
    mf, me = ctx.main()
    allitems = []
    for verdict in S.VERDICTS:
        g = d[d.verdict == verdict].sort_values("p_top", ascending=False).head(k)
        items = []
        for r in g.itertuples(index=False):
            cp = _card_path(root, c.loc[r.image_id].split, r.image_id)
            if cp is None:
                continue
            items.append({"image": load_rgb(cp, max_side=640), "verdict": verdict,
                          "p": {v: float(getattr(r, f"p_{v}")) for v in S.VERDICTS},
                          "stable": bool(r.order_agree), "outlet": str(c.loc[r.image_id].source),
                          "card_label": "forged" if int(c.loc[r.image_id].is_fake) else "real"})
        if items:
            FP.plot_verdict_cards(items, ctx.journal.path("final", f"verdict_cards__{verdict}"),
                                  f"{FP.VERDICT_NAMES[verdict].capitalize()} ({name}, flow {mf}, evidence {me})")
        allitems += items
    FP.plot_verdict_cards(allitems, ctx.journal.path("final", "verdict_cards"),
                          f"Cards and news verdicts ({name}, flow {mf}, evidence {me}); card label = look, not news truth",
                          show)


# ====================================================================== download
def package(ctx: Phase4) -> dict:
    from ..report.export import package_outputs

    ctx.journal.write_index(TITLE)
    return package_outputs(ctx.out.name, include_weights=False, exclude=["cache/*"],
                           extra={"cache": ctx.out / "cache"})
