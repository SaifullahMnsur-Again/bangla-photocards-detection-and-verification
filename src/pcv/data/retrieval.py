"""Evidence retrieval for phase 4: web / news search, page fetching, text extraction, passages.

Every search result and every fetched page is cached on disk (one JSON file each), so an interrupted run resumes where
it stopped and every language model is judged on exactly the same evidence.

Backends (each optional, each throttled on its own):
    ddg_text   DuckDuckGo-style web search (package `ddgs`, a metasearch library; no key)
    ddg_news   same library, news vertical (has publication dates)
    gnews      Google News RSS search (no key); dates via after:/before:, optional site: restriction
    news_sites Google News RSS restricted to Bangladeshi outlet sites (one OR'ed site: query)
    factcheck  web search restricted to each fact-checking site (site:<domain>)
    gdelt      GDELT DOC 2.0 article search (English query; recent months only)
Google News links are redirects that need JavaScript, so gnews hits are used as headline evidence (title + outlet +
date) and not fetched; web hits and the card's own QR link are fetched and their article text extracted.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
MAX_BYTES = 3 * 2 ** 20
MAX_TEXT = 30000


# ---------------------------------------------------------------- small helpers
def key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def domain_of(url: str) -> str:
    try:
        d = urllib.parse.urlsplit(url).netloc.lower().split("@")[-1].split(":")[0]
    except Exception:
        return ""
    return d[4:] if d.startswith("www.") else d


def domain_in(d: str, lst) -> bool:
    return any(d == x or d.endswith("." + x) for x in (lst or []))


class DiskCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, k: str) -> Path:
        return self.root / k[:2] / f"{k}.json"

    def get(self, k: str):
        p = self._p(k)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def put(self, k: str, obj) -> None:
        p = self._p(k)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


class Throttle:
    """At most one call per `interval` seconds for one backend (shared by all worker threads)."""

    def __init__(self, interval: float):
        self.interval, self.next, self.lock = float(interval), 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


def _date_iso(s) -> str:
    """Best-effort ISO date (YYYY-MM-DD) from an RFC-822 / ISO / GDELT timestamp."""
    if not s:
        return ""
    s = str(s).strip()
    m = re.match(r"(\d{4})-?(\d{2})-?(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(s).date().isoformat()
    except Exception:
        return ""


# ---------------------------------------------------------------- backends
def _ddgs():
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # older package name
    return DDGS()


def ddg_text(query: str, n: int, region: str = "wt-wt", **_) -> list[dict]:
    res = _ddgs().text(query, region=region, safesearch="off", max_results=n) or []
    return [{"title": r.get("title", ""), "url": r.get("href") or r.get("url", ""), "snippet": r.get("body", ""),
             "date": "", "outlet": ""} for r in res]


def ddg_news(query: str, n: int, region: str = "wt-wt", **_) -> list[dict]:
    res = _ddgs().news(query, region=region, safesearch="off", max_results=n) or []
    return [{"title": r.get("title", ""), "url": r.get("url") or r.get("href", ""), "snippet": r.get("body", ""),
             "date": _date_iso(r.get("date")), "outlet": r.get("source", "")} for r in res]


def gnews(query: str, n: int, hl: str = "bn", gl: str = "BD", ceid: str = "BD:bn", after: str = "", before: str = "",
          sites=None, timeout: float = 20, **_) -> list[dict]:
    import requests

    q = query
    if sites:
        q += " (" + " OR ".join(f"site:{s}" for s in sites) + ")"
    if after:
        q += f" after:{after}"
    if before:
        q += f" before:{before}"
    url = (f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl={hl}&gl={gl}"
           f"&ceid={urllib.parse.quote(ceid)}")
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for it in root.iter("item"):
        src = it.find("source")
        title = (it.findtext("title") or "").strip()
        outlet = (src.text or "").strip() if src is not None else ""
        if outlet and title.endswith(" - " + outlet):  # Google appends " - <outlet>" to the headline
            title = title[: -len(outlet) - 3].strip()
        out.append({"title": title, "url": it.findtext("link") or "", "snippet": "",
                    "date": _date_iso(it.findtext("pubDate")), "outlet": outlet,
                    "outlet_url": src.get("url", "") if src is not None else ""})
        if len(out) >= n:
            break
    return out


def gdelt(query: str, n: int, after: str = "", before: str = "", timeout: float = 30, **_) -> list[dict]:
    import requests

    p = {"query": query, "mode": "ArtList", "format": "json", "maxrecords": str(n), "sort": "HybridRel"}
    if after:
        p["startdatetime"] = after.replace("-", "") + "000000"
    if before:
        p["enddatetime"] = before.replace("-", "") + "235959"
    r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=p, headers={"User-Agent": UA},
                     timeout=timeout)
    r.raise_for_status()
    try:
        arts = r.json().get("articles", [])
    except ValueError:  # GDELT answers plain text for malformed / too-short queries
        return []
    return [{"title": a.get("title", ""), "url": a.get("url", ""), "snippet": "", "date": _date_iso(a.get("seendate")),
             "outlet": a.get("domain", "")} for a in arts]


BACKENDS = {"ddg_text": ddg_text, "ddg_news": ddg_news, "gnews": gnews, "news_sites": gnews, "factcheck": ddg_text,
            "gdelt": gdelt}
FETCHABLE = {"ddg_text", "ddg_news", "factcheck", "gdelt", "qr"}


# ---------------------------------------------------------------- search runner
def run_searches(jobs: list[dict], cache: DiskCache, bcfg: dict, log=print, retries: int = 3,
                 max_consecutive_failures: int = 25, workers: int = 4) -> dict:
    """jobs: [{backend, query, params}] (deduplicated here). Returns {job_key: {"hits": [...]} | {"error": str}}.
    Successful results (also empty ones) are cached; errors are not, so a re-run retries them."""
    from concurrent.futures import ThreadPoolExecutor

    uniq = {}
    for j in jobs:
        uniq.setdefault(job_key(j), j)
    out, todo = {}, []
    for k, j in uniq.items():
        c = cache.get(k)
        if c is not None:
            out[k] = c
        else:
            todo.append((k, j))
    throttles = {b: Throttle(float((bcfg.get(b) or {}).get("interval", 1.0))) for b in BACKENDS}
    fails = {b: 0 for b in BACKENDS}
    dead: set = set()
    lock = threading.Lock()
    done = [0]
    log(f"[search] {len(uniq)} unique queries, {len(uniq) - len(todo)} cached, {len(todo)} to run")

    def one(kj):
        k, j = kj
        b = j["backend"]
        if b in dead:
            return k, {"error": "backend switched off after repeated failures"}
        fn = BACKENDS[b]
        p = {**{kk: vv for kk, vv in (bcfg.get(b) or {}).items() if kk not in ("enabled", "interval", "n")},
             **j.get("params", {})}
        n = int(j.get("n", (bcfg.get(b) or {}).get("n", 8)))
        err = ""
        for a in range(retries):
            throttles[b].wait()
            try:
                hits = fn(j["query"], n, **p)
                res = {"hits": hits, "backend": b, "query": j["query"]}
                cache.put(k, res)
                with lock:
                    fails[b] = 0
                return k, res
            except Exception as e:  # network, rate limit, parse errors
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(min(60.0, 5.0 * 3 ** a))
        with lock:
            fails[b] += 1
            if fails[b] >= max_consecutive_failures and b not in dead:
                dead.add(b)
                log(f"[search] WARNING backend {b} switched off after {fails[b]} consecutive failures (last: {err})")
        return k, {"error": err, "backend": b, "query": j["query"]}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for k, res in ex.map(one, todo):
            out[k] = res
            done[0] += 1
            if done[0] % 100 == 0 or done[0] == len(todo):
                el = time.time() - t0
                log(f"[search] {done[0]}/{len(todo)} queries ({el / 60:.1f} min, "
                    f"~{el / done[0] * (len(todo) - done[0]) / 60:.0f} min left)")
    return out


def job_key(j: dict) -> str:
    return key(j["backend"], j["query"], j.get("params", {}))


# ---------------------------------------------------------------- page fetching + extraction
def _extract(html: str, url: str) -> dict:
    try:
        import trafilatura

        text = trafilatura.extract(html, url=url, include_comments=False, include_tables=False,
                                   favor_precision=True) or ""
        meta = trafilatura.extract_metadata(html, default_url=url)
        title = (getattr(meta, "title", "") or "") if meta else ""
        date = (getattr(meta, "date", "") or "") if meta else ""
        return {"text": text[:MAX_TEXT], "title": title, "date": _date_iso(date)}
    except ImportError:
        pass
    t = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    paras = re.findall(r"<p[^>]*>(.*?)</p>", html, re.S | re.I)
    text = "\n".join(re.sub(r"<[^>]+>", " ", p) for p in paras)
    import html as _h

    return {"text": _h.unescape(re.sub(r"[ \t]+", " ", text))[:MAX_TEXT],
            "title": _h.unescape(t.group(1).strip()) if t else "", "date": ""}


def fetch_page(url: str, timeout: float = 15) -> dict:
    import requests

    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "bn,en;q=0.8"}, timeout=(6, timeout),
                         allow_redirects=True, stream=True)
        ctype = r.headers.get("content-type", "")
        if r.status_code >= 400:
            return {"url": url, "status": r.status_code, "error": f"HTTP {r.status_code}"}
        if "html" not in ctype and "xml" not in ctype:
            return {"url": url, "status": r.status_code, "error": f"not html ({ctype[:40]})"}
        raw = r.raw.read(MAX_BYTES, decode_content=True)
        enc = r.encoding if r.encoding and r.encoding.lower() not in ("iso-8859-1", "ascii") else None
        if not enc:
            m = re.search(rb'charset=["\']?([\w-]+)', raw[:4000])
            enc = m.group(1).decode() if m else "utf-8"
        html = raw.decode(enc, errors="replace")
        ex = _extract(html, r.url)
        return {"url": url, "final_url": r.url, "status": r.status_code, **ex}
    except Exception as e:
        return {"url": url, "status": 0, "error": f"{type(e).__name__}: {str(e)[:200]}", "transient": True}


def fetch_pages(urls: list[str], cache: DiskCache, log=print, workers: int = 16, timeout: float = 15) -> dict:
    """{url: page}; pages are cached (transient network errors are not)."""
    from concurrent.futures import ThreadPoolExecutor

    urls = list(dict.fromkeys(u for u in urls if u and u.startswith("http")))
    out, todo = {}, []
    for u in urls:
        c = cache.get(key("page", u))
        if c is not None:
            out[u] = c
        else:
            todo.append(u)
    log(f"[fetch] {len(urls)} pages, {len(urls) - len(todo)} cached, {len(todo)} to fetch")
    t0 = time.time()

    def one(u):
        p = fetch_page(u, timeout)
        if not p.get("transient"):
            cache.put(key("page", u), p)
        return u, p

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (u, p) in enumerate(ex.map(one, todo), 1):
            out[u] = p
            if i % 200 == 0 or i == len(todo):
                log(f"[fetch] {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    return out


# ---------------------------------------------------------------- passages
def passages(text: str, words: int = 80, overlap: int = 20, max_n: int = 20) -> list[str]:
    """Sliding windows of ~`words` words over the article text, aligned to sentence ends where possible."""
    if not text:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[।.!?])\s+|\n+", text) if len(s.strip()) > 1]
    out, cur = [], []
    for s in sents:
        w = s.split()
        if cur and len(cur) + len(w) > words:
            out.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur += w
        while len(cur) > words * 2:  # one very long "sentence"
            out.append(" ".join(cur[:words]))
            cur = cur[words - overlap:]
        if len(out) >= max_n:
            break
    if cur and len(out) < max_n:
        out.append(" ".join(cur))
    return out[:max_n]


def date_window(date: str, days_before: int, days_after: int) -> tuple[str, str]:
    if not date:
        return "", ""
    d = dt.date.fromisoformat(date)
    return (d - dt.timedelta(days=days_before)).isoformat(), (d + dt.timedelta(days=days_after)).isoformat()
