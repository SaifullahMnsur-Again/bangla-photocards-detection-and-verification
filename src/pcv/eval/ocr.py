"""OCR of cropped photocard parts (Bengali + English): engines, comparison statistics, gold-text scoring.

Engines (pluggable, ``make_engine(name, cfg)``; ``cfg["kind"]`` selects the implementation):
    easyocr         EasyOCR (PyTorch, GPU), languages ["bn", "en"]; CTC decoder greedy or beamsearch
    tesseract       Tesseract 5 LSTM, "ben+eng", distro (tessdata_fast) models, CPU (optional baseline)
    tesseract_best  Tesseract 5 LSTM, "ben+eng", tessdata_best models (downloaded once), CPU (optional baseline)
Edit distances use rapidfuzz (C++) when installed, a pure-Python fallback otherwise.

Without ground-truth text the comparison reports what can be measured honestly: speed per crop,
empty-output rate, engine confidence, script mix (Bengali / Latin / digits) and agreement between
engines (1 − normalised edit distance). With a hand-checked gold file (template written by
``write_gold_template``), CER / WER / exact match per engine and class are computed too.
All text is Unicode NFC-normalised with whitespace collapsed before any comparison.
"""
from __future__ import annotations

import base64
import html
import io
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BN = re.compile(r"[ঀ-৿]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9০-৯]")
TESSDATA_BEST = "https://github.com/tesseract-ocr/tessdata_best/raw/main/{lang}.traineddata"


def norm(t) -> str:
    if not isinstance(t, str):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()


try:  # C++ implementation (strings and token lists)
    from rapidfuzz.distance import Levenshtein as _RF
except ImportError:  # pragma: no cover
    _RF = None


def levenshtein(a, b) -> int:
    if _RF is not None:
        return int(_RF.distance(a, b))
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gold: str) -> float:
    pred, gold = norm(pred), norm(gold)
    return levenshtein(pred, gold) / max(len(gold), 1)


def wer(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    return levenshtein(p, g) / max(len(g), 1)


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a and not b:
        return 1.0
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def script_mix(t: str) -> dict:
    t = norm(t)
    n = max(len(t.replace(" ", "")), 1)
    return {"n_chars": len(t), "bn_frac": len(BN.findall(t)) / n, "latin_frac": len(LATIN.findall(t)) / n,
            "digit_frac": len(DIGIT.findall(t)) / n}


def prepare_crop(im, min_h: int = 48, target_h: int = 72, max_scale: float = 4.0):
    """Upscale small crops (OCR engines struggle below ~30 px text height)."""
    w, h = im.size
    if h < min_h:
        s = min(max_scale, target_h / max(h, 1))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), 3)  # 3 = BICUBIC
    return im


# ---------------------------------------------------------------- engines
class EasyOCREngine:
    def __init__(self, cfg: dict):
        import easyocr
        import torch

        self.name = cfg.get("name", "easyocr")
        self.reader = easyocr.Reader(list(cfg.get("langs", ["bn", "en"])), gpu=torch.cuda.is_available(), verbose=False)
        self.kw = {"decoder": str(cfg.get("decoder", "greedy")), "beamWidth": int(cfg.get("beam_width", 5)),
                   "batch_size": int(cfg.get("batch_size", 16))}  # batch_size: text lines recognised per GPU batch

    def read(self, im, cls: str | None = None) -> tuple[str, float]:
        res = self.reader.readtext(np.asarray(prepare_crop(im)), detail=1, paragraph=False, **self.kw)
        if not res:
            return "", float("nan")
        items = []
        for box, text, conf in res:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append((min(ys), max(ys), min(xs), text, float(conf)))
        hmed = np.median([b - a for a, b, *_ in items]) or 1
        items.sort(key=lambda r: (round(r[0] / (0.6 * hmed)), r[2]))  # reading order: lines, then left->right
        text = " ".join(t for *_, t, _c in items)
        w = np.array([max(len(t), 1) for *_, t, _c in items], float)
        return text, float(np.average([c for *_, c in items], weights=w))


class TesseractEngine:
    def __init__(self, cfg: dict):
        import shutil

        import pytesseract

        if not shutil.which("tesseract"):
            raise RuntimeError("tesseract binary not found (apt-get install tesseract-ocr tesseract-ocr-ben)")
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # parallel crops, not threads inside one tesseract call
        self.pt = pytesseract
        self.name = cfg.get("name", "tesseract")
        self.lang = cfg.get("lang", "ben+eng")
        self.psm = dict(cfg.get("psm", {"default": 6, "date": 7, "url": 7, "source": 7}))
        self.extra = ""
        if cfg.get("tessdata") == "best":
            from ..paths import CACHE_DIR

            d = Path(CACHE_DIR) / "tessdata_best"
            d.mkdir(parents=True, exist_ok=True)
            import urllib.request

            for lang in self.lang.split("+"):
                f = d / f"{lang}.traineddata"
                if not f.exists() or f.stat().st_size < 1000:
                    urllib.request.urlretrieve(TESSDATA_BEST.format(lang=lang), f)
            self.extra = f' --tessdata-dir "{d}"'
        self.pt.get_tesseract_version()

    def read(self, im, cls: str | None = None) -> tuple[str, float]:
        psm = self.psm.get(cls, self.psm.get("default", 6))
        d = self.pt.image_to_data(prepare_crop(im), lang=self.lang, config=f"--oem 1 --psm {psm}{self.extra}",
                                  output_type=self.pt.Output.DICT)
        lines, confs = {}, []
        for i, w in enumerate(d["text"]):
            c = float(d["conf"][i])
            if not w.strip() or c < 0:
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append(w)
            confs.append((c / 100.0, len(w)))
        text = " ".join(" ".join(v) for _, v in sorted(lines.items()))
        conf = float(np.average([c for c, _ in confs], weights=[n for _, n in confs])) if confs else float("nan")
        return text, conf


def make_engine(name: str, cfg: dict | None = None):
    cfg = dict(cfg or {})
    cfg.setdefault("name", name)
    kind = cfg.get("kind", name)
    if kind == "easyocr":
        return EasyOCREngine(cfg)
    if kind == "tesseract":
        return TesseractEngine(cfg)
    if kind == "tesseract_best":
        cfg.setdefault("tessdata", "best")
        return TesseractEngine(cfg)
    raise ValueError(f"unknown OCR engine {name!r}")


def decode_qr(im) -> str:
    try:
        import cv2

        text, _, _ = cv2.QRCodeDetector().detectAndDecode(np.asarray(prepare_crop(im, 120, 240))[:, :, ::-1].copy())
        return text or ""
    except Exception:
        return ""


# ---------------------------------------------------------------- running
def run_engine(engine, crops: list[dict], workers: int = 1, progress=None) -> pd.DataFrame:
    """crops: dicts with crop_id, cls_name, image (PIL). -> one row per crop."""
    from concurrent.futures import ThreadPoolExecutor

    def one(c):
        t = time.perf_counter()
        try:
            text, conf = engine.read(c["image"], c.get("cls_name"))
            err = ""
        except Exception as e:  # noqa: BLE001
            text, conf, err = "", float("nan"), repr(e)[:200]
        return {"crop_id": c["crop_id"], "class": c.get("cls_name"), "image_id": c.get("image_id"),
                "engine": engine.name, "text": norm(text), "conf": conf,
                "time_ms": (time.perf_counter() - t) * 1e3, "error": err, **script_mix(text)}

    wrap = progress or (lambda it: it)
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            rows = list(wrap(ex.map(one, crops)))  # the bar advances as crops FINISH
    else:
        rows = [one(c) for c in wrap(crops)]
    df = pd.DataFrame(rows, columns=["crop_id", "class", "image_id", "engine", "text", "conf", "time_ms", "error",
                                     "n_chars", "bn_frac", "latin_frac", "digit_frac"])
    df["empty"] = df.n_chars == 0
    return df


def engine_summary(df: pd.DataFrame, by_class: bool = False) -> pd.DataFrame:
    keys = ["engine", "class"] if by_class else ["engine"]
    g = df.groupby(keys)
    return pd.DataFrame({
        "n_crops": g.size(),
        "time_ms_median": g.time_ms.median(), "time_ms_p90": g.time_ms.quantile(0.9),
        "empty_rate": g.empty.mean(), "conf_mean": g.conf.mean(), "chars_mean": g.n_chars.mean(),
        "bn_frac_mean": g.bn_frac.mean(), "latin_frac_mean": g.latin_frac.mean(), "errors": g.error.apply(lambda s: (s != "").sum()),
    }).reset_index()


def agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Mean pairwise similarity (1 − normalised edit distance) between engines over the same crops."""
    wide = df.pivot_table(index="crop_id", columns="engine", values="text", aggfunc="first")
    eng = list(wide.columns)
    M = pd.DataFrame(np.eye(len(eng)), index=eng, columns=eng)
    for i, a in enumerate(eng):
        for b in eng[i + 1:]:
            v = float(np.mean([similarity(x, y) for x, y in zip(wide[a].fillna(""), wide[b].fillna(""))]))
            M.loc[a, b] = M.loc[b, a] = v
    return M


def gold_scores(df: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """gold: crop_id, gold_text (non-empty rows only). -> per engine × class CER / WER / exact."""
    g = gold[gold.gold_text.fillna("").map(norm) != ""][["crop_id", "gold_text"]]
    d = df.merge(g, on="crop_id")
    if d.empty:
        return pd.DataFrame()
    d["cer"] = [cer(p, t) for p, t in zip(d.text, d.gold_text)]
    d["wer"] = [wer(p, t) for p, t in zip(d.text, d.gold_text)]
    d["exact"] = [norm(p) == norm(t) for p, t in zip(d.text, d.gold_text)]
    rows = []
    for keys, grp in list(d.groupby("engine")) + list(d.groupby(["engine", "class"])):
        eng, cls = (keys, "ALL") if isinstance(keys, str) else keys
        rows.append({"engine": eng, "class": cls, "n": len(grp), "cer": grp.cer.mean(), "wer": grp.wer.mean(),
                     "exact": grp.exact.mean()})
    return pd.DataFrame(rows)


def choose_engine(summary: pd.DataFrame, agree: pd.DataFrame, gold: pd.DataFrame | None) -> tuple[str, str]:
    """Gold CER if available (lowest); otherwise highest mean agreement with the other engines."""
    if gold is not None and len(gold):
        g = gold[gold["class"] == "ALL"].sort_values("cer")
        return str(g.engine.iat[0]), f"lowest CER on {int(g.n.iat[0])} gold crops ({g.cer.iat[0]:.3f})"
    if agree is not None and len(agree) > 1:
        cons = (agree.sum(1) - 1) / (len(agree) - 1)
        e = str(cons.idxmax())
        return e, f"no gold text: highest mean agreement with the other engines ({cons.max():.3f}); add gold text to confirm"
    e = str(summary.sort_values("empty_rate").engine.iat[0])
    return e, "single engine"


# ---------------------------------------------------------------- review material
def _b64(im, max_side: int = 420) -> str:
    """Base64 JPEG (q85) for embedding in HTML (data:image/jpeg)."""
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def write_gallery(crops: list[dict], df: pd.DataFrame, out: Path, title: str, per_class: int = 6, seed: int = 0) -> Path:
    """HTML page (browsers shape Bengali correctly; matplotlib does not): crop + every engine's text."""
    rng = np.random.default_rng(seed)
    by_cls: dict = {}
    for c in crops:
        by_cls.setdefault(c["cls_name"], []).append(c)
    wide = df.pivot_table(index="crop_id", columns="engine", values="text", aggfunc="first")
    engines = list(wide.columns)
    parts = [f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>"
             "body{font-family:'Noto Sans Bengali','Noto Sans',sans-serif;margin:24px;color:#191919}"
             "td{border-bottom:1px solid #e7e7e7;padding:8px;vertical-align:top;font-size:15px}"
             "th{text-align:left;color:#666;font-weight:600;padding:8px}img{max-width:420px;border:1px solid #c2c2c2}"
             "h2{margin-top:32px}</style></head><body>", f"<h1>{html.escape(title)}</h1>"]
    for cls, items in sorted(by_cls.items()):
        pick = [items[i] for i in sorted(rng.choice(len(items), min(per_class, len(items)), replace=False))]
        parts.append(f"<h2>{html.escape(cls)}</h2><table><tr><th>crop</th>"
                     + "".join(f"<th>{html.escape(e)}</th>" for e in engines) + "</tr>")
        for c in pick:
            row = wide.loc[c["crop_id"]] if c["crop_id"] in wide.index else {}
            parts.append(f"<tr><td><img src='data:image/jpeg;base64,{_b64(c['image'])}'><br>"
                         f"<small>{html.escape(c['crop_id'])}</small></td>"
                         + "".join(f"<td>{html.escape(str(row.get(e, '')) if len(row) else '')}</td>" for e in engines)
                         + "</tr>")
        parts.append("</table>")
    parts.append("</body></html>")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return out


def write_gold_template(crops: list[dict], df: pd.DataFrame, out_dir: Path, per_class: int = 20, seed: int = 0) -> Path:
    """Sample crops per class -> <out_dir>/crops/*.png + ocr_gold_template.csv (fill `gold_text`, UTF-8 BOM for Excel)."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    by_cls: dict = {}
    for c in crops:
        by_cls.setdefault(c["cls_name"], []).append(c)
    wide = df.pivot_table(index="crop_id", columns="engine", values="text", aggfunc="first")
    rows = []
    for cls, items in sorted(by_cls.items()):
        for i in sorted(rng.choice(len(items), min(per_class, len(items)), replace=False)):
            c = items[i]
            f = out_dir / "crops" / f"{c['crop_id']}.png"
            c["image"].save(f)
            r = {"crop_id": c["crop_id"], "class": cls, "image_id": c["image_id"], "crop_file": f"crops/{f.name}",
                 "gold_text": ""}
            if c["crop_id"] in wide.index:
                r.update({f"suggestion_{e}": wide.at[c["crop_id"], e] for e in wide.columns})
            rows.append(r)
    p = out_dir / "ocr_gold_template.csv"
    pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8-sig")
    return p
