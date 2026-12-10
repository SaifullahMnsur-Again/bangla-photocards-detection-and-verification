"""Phase 4 input: the claim of a photocard, built from its phase-2 OCR text (title, body text, speaker, date, QR code).

OCR text is cleaned conservatively (whitespace, symbol-only tokens, stray Latin fragments inside Bengali text); spelling
is NOT corrected here: that is the optional SLM rewrite flow, so the effect of correcting OCR can be measured.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN_MONTHS = {"জানুয়ারি": 1, "জানুয়ারী": 1, "ফেব্রুয়ারি": 2, "ফেব্রুয়ারী": 2, "মার্চ": 3, "এপ্রিল": 4, "মে": 5,
              "জুন": 6, "জুলাই": 7, "আগস্ট": 8, "আগষ্ট": 8, "সেপ্টেম্বর": 9, "অক্টোবর": 10, "নভেম্বর": 11,
              "ডিসেম্বর": 12}
BN_MONTHS = {unicodedata.normalize("NFC", k): v for k, v in _BN_MONTHS.items()}
EN_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                              "nov", "dec"])}
_BN = re.compile(r"[ঀ-৿]")
_URL = re.compile(r"https?://[^\s|]+", re.I)


def nfc(s) -> str:
    return unicodedata.normalize("NFC", s) if isinstance(s, str) else ""


def bengali_share(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(1 for c in letters if _BN.match(c)) / len(letters) if letters else 0.0


def language(s: str) -> str:
    if not s.strip():
        return ""
    b = bengali_share(s)
    return "bn" if b >= 0.8 else "en" if b <= 0.2 else "mixed"


def _keep(tok: str, bn_text: bool) -> bool:
    letters = sum(c.isalpha() for c in tok)
    if _BN.search(tok):
        return True
    if letters == 0:
        return bool(re.fullmatch(r"\d+([.,:/-]\d+)*%?", tok))  # plain numbers survive, symbol junk does not
    if letters / len(tok) < 0.6:
        return False  # mixed symbol junk such as "[:F]08["
    return not bn_text or letters >= 3  # short Latin fragments inside Bengali text are OCR noise


def clean_ocr(s) -> str:
    """Conservative clean-up of OCR text; multi-box text joined by ' | ' becomes one string."""
    s = nfc(s).replace("‌", "").replace("‍", "")
    s = re.sub(r"\s*\|\s*", " ", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    bn_text = bengali_share(s) >= 0.5
    toks = [t for t in s.split() if _keep(t, bn_text)]
    return re.sub(r"\s+", " ", " ".join(toks)).strip(" '\"-–—:;,")


def parse_date(s) -> tuple[str, str]:
    """('YYYY-MM-DD', 'day') | ('YYYY-MM-01', 'month') | ('', '') from Bengali / English OCR date text."""
    s = nfc(s).translate(BN_DIGITS).lower()
    if not s.strip():
        return "", ""
    m = re.search(r"\b(\d{1,2})[./-](\d{1,2})[./-](20\d\d)\b", s)  # numeric, day first (Bangladeshi convention)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-{d:02d}", "day"
    ym = re.search(r"(20\d\d)", s)
    if not ym:
        return "", ""
    year = int(ym.group(1))
    month = None
    for name, v in sorted(BN_MONTHS.items(), key=lambda kv: -len(kv[0])):  # longest first ("মে" is short)
        if name in s:
            month = v
            break
    if month is None:  # OCR often drops a reph or vowel sign ("মাচ" for "মার্চ"): closest month name
        import difflib

        for w in re.findall(r"[ঀ-৿]{2,}", s):
            hit = difflib.get_close_matches(w, list(BN_MONTHS), n=1, cutoff=0.7)
            if hit:
                month = BN_MONTHS[hit[0]]
                break
    if month is None:
        for w in re.findall(r"[a-z]+", s):
            if w[:3] in EN_MONTHS and (len(w) >= 3):
                month = EN_MONTHS[w[:3]]
                break
    if month is None:
        return "", ""
    rest = s[:ym.start()] + " " + s[ym.end():]
    days = [int(x) for x in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", rest) if 1 <= int(x) <= 31]
    if days:
        return f"{year:04d}-{month:02d}-{days[0]:02d}", "day"
    return f"{year:04d}-{month:02d}-01", "month"


def qr_urls(s) -> list[str]:
    return [u.rstrip(".,;)") for u in _URL.findall(nfc(s))]


def build_claims(cards: pd.DataFrame, min_words: int = 3, context_words: int = 40) -> pd.DataFrame:
    """One row per card: cleaned title / context / speaker, parsed date, QR links, language, claim text."""
    rows = []
    for r in cards.itertuples(index=False):
        g = lambda c: getattr(r, c, "") if isinstance(getattr(r, c, ""), str) else ""  # noqa: E731
        title, text, speaker = clean_ocr(g("text_title")), clean_ocr(g("text_text")), clean_ocr(g("text_speaker"))
        ctx_words = text.split()[:context_words]
        if len(title.split()) < min_words and len(ctx_words) >= min_words:  # no readable headline: body text instead
            title, ctx_words = " ".join(ctx_words[:30]), ctx_words[30:]
        claim = f"{speaker}: {title}" if speaker and title else title
        date, prec = parse_date(g("text_date"))
        urls = qr_urls(g("qr_text"))
        rows.append({"image_id": r.image_id, "split": r.split, "is_fake": int(r.is_fake), "source": r.source,
                     "title_ocr": nfc(g("text_title")), "title": title, "context": " ".join(ctx_words),
                     "speaker": speaker, "date_ocr": nfc(g("text_date")), "date": date, "date_precision": prec,
                     "qr_url": urls[0] if urls else "", "claim": claim, "lang": language(claim),
                     "n_words": len(claim.split()), "has_claim": len(title.split()) >= min_words})
    return pd.DataFrame(rows)
