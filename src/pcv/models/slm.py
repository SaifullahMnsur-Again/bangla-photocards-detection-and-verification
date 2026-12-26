"""Small language models (<= ~3B) for phase 4 and the multilingual passage embedder.

Verdicts are scored, not parsed: the prompt lists three options as (A)/(B)/(C) and ends with "Answer: (", and the
model's next-token probabilities of A, B and C are read off. This works the same for chat and base models, always gives
a valid answer and a probability, and is deterministic. The options are presented in several rotated orders and the
probabilities averaged per verdict, which cancels letter-position bias; whether the top verdict is the same in every
order is a label-free stability measure.
"""
from __future__ import annotations

import gc
import json
import os
import re
import threading

import numpy as np

_LOAD_LOCK = threading.Lock()  # model loading is serialised across the per-GPU threads (see SLM.__init__)

VERDICTS = ("supported", "refuted", "nee")  # nee = not enough evidence
OPTION_TEXT = {
    "supported": "SUPPORTED: the evidence reports the same event or statement as the claim.",
    "refuted": "REFUTED: the evidence contradicts the claim, or a fact-check says it is false or fabricated.",
    "nee": "NOT ENOUGH EVIDENCE: the evidence is unrelated to the claim or does not settle it.",
}
SYSTEM = ("You are a careful fact-checker for Bangladeshi news. You judge a claim only by the evidence given, "
          "never by your own knowledge. The claim was read by OCR from a news photocard and can contain spelling "
          "errors.")


def hf_token() -> str | None:
    """HF token for gated models: env HF_TOKEN, else the Kaggle secret HF_TOKEN. Never printed."""
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if t:
        return t
    try:
        from kaggle_secrets import UserSecretsClient

        t = UserSecretsClient().get_secret("HF_TOKEN")
        if t:
            os.environ["HF_TOKEN"] = t
        return t or None
    except Exception:
        return None


def _dtype_kw(torch_dtype) -> dict:
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": torch_dtype} if (major, minor) >= (4, 56) else {"torch_dtype": torch_dtype}


def delete_weights(hf_id: str) -> None:
    """Remove a model's downloaded files from the Hugging Face cache (8 models do not fit Kaggle's disk together)."""
    import shutil
    from pathlib import Path

    try:
        from huggingface_hub import constants

        root = Path(constants.HF_HUB_CACHE)
    except Exception:
        root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    shutil.rmtree(root / ("models--" + hf_id.replace("/", "--")), ignore_errors=True)


def free_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class SLM:
    """A causal (or multimodal, used text-only) language model on one device."""

    def __init__(self, spec: dict, device):
        import torch
        import transformers
        from transformers import AutoTokenizer

        self.spec, self.device = spec, device
        hf_id = spec["hf_id"]
        tok_kw = {"token": hf_token(), "trust_remote_code": bool(spec.get("trust_remote_code", False))}
        try:
            self.tok = AutoTokenizer.from_pretrained(hf_id, **tok_kw)
        except Exception:
            from transformers import AutoProcessor

            self.tok = AutoProcessor.from_pretrained(hf_id, **tok_kw).tokenizer
        dtype = getattr(torch, spec.get("dtype", "float16"))
        kw = {**tok_kw, **_dtype_kw(dtype), "low_cpu_mem_usage": True}
        if spec.get("attn"):
            kw["attn_implementation"] = spec["attn"]
        errs, self.model = [], None
        # One load at a time across threads: recent transformers builds the model on the meta device and ties the
        # embeddings in process-global state, so two threads loading at once leave lm_head on meta ("Cannot copy
        # out of meta tensor", "lm_head.weight MISSING"). Inference afterwards runs in parallel on both GPUs.
        with _LOAD_LOCK:
            for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
                cls = getattr(transformers, cls_name, None)
                if cls is None:
                    continue
                try:
                    try:  # straight onto the target GPU (accelerate), no CPU copy and no .to() afterwards
                        self.model = cls.from_pretrained(hf_id, device_map={"": str(device)}, **kw)
                    except (ImportError, TypeError) as e:
                        errs.append(f"{cls_name} device_map: {str(e)[:120]}")
                        self.model = cls.from_pretrained(hf_id, **kw).to(device)
                    self.loader = cls_name
                    break
                except (ValueError, KeyError, TypeError, OSError) as e:
                    errs.append(f"{cls_name}: {str(e)[:160]}")
                    if isinstance(e, OSError) and ("gated" in str(e).lower() or "401" in str(e) or "403" in str(e)):
                        raise RuntimeError(f"{hf_id} is gated: accept its licence on Hugging Face and add a Kaggle "
                                           "secret HF_TOKEN") from e
            if self.model is None:
                raise RuntimeError(f"could not load {hf_id}: " + " | ".join(errs))
            meta = [n for n, p in self.model.named_parameters() if p.is_meta]
            if meta and hasattr(self.model, "tie_weights"):
                self.model.tie_weights()
                meta = [n for n, p in self.model.named_parameters() if p.is_meta]
            if meta:
                raise RuntimeError(f"{hf_id}: weights left on the meta device after loading: {meta[:5]}")
        self.model.eval()
        self.params_B = sum(p.numel() for p in self.model.parameters()) / 1e9
        self.chat = bool(getattr(self.tok, "chat_template", None)) and spec.get("kind", "chat") != "base"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.letter_ids = {L: self._letter_ids(L) for L in "ABC"}
        self.max_len = int(spec.get("max_len", 4096))

    def _letter_ids(self, L: str) -> list[int]:
        ids = set()
        for v in (L, " " + L):
            t = self.tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        if not ids:
            ids.add(self.tok.encode(L, add_special_tokens=False)[0])
        return sorted(ids)

    def render(self, system: str, user: str, prefix: str = "") -> str:
        if not self.chat:
            return f"{system}\n\n{user}\n\n{prefix}"
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        try:
            s = self.tok.apply_chat_template(msgs, **kw)
        except Exception:  # templates without a system role
            s = self.tok.apply_chat_template([{"role": "user", "content": f"{system}\n\n{user}"}], **kw)
        return s + prefix

    def n_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def _ids(self, text: str):
        enc = self.tok(text, return_tensors="pt", add_special_tokens=not self.chat)
        ids = enc["input_ids"][:, -self.max_len:]
        return ids.to(self.device)

    def letter_probs(self, text: str) -> np.ndarray:
        """P(A), P(B), P(C) of the next token, renormalised over the three letters."""
        import torch

        with torch.inference_mode():
            logits = self.model(input_ids=self._ids(text)).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        s = torch.stack([torch.logsumexp(lp[self.letter_ids[L]], 0) for L in "ABC"])
        if not torch.isfinite(s).all():
            raise FloatingPointError("non-finite logits (fp16 overflow?)")
        return torch.softmax(s, 0).cpu().numpy()

    def generate(self, text: str, max_new_tokens: int = 200) -> str:
        import torch

        ids = self._ids(text)
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        del self.model
        free_gpu()


# ---------------------------------------------------------------- prompts
ORDERS = [("supported", "refuted", "nee"), ("refuted", "nee", "supported"), ("nee", "supported", "refuted"),
          ("supported", "nee", "refuted"), ("refuted", "supported", "nee"), ("nee", "refuted", "supported")]


def evidence_block(ev: list[dict], budget_tokens: int, count) -> str:
    """Numbered evidence lines within a token budget (passages are already ranked best first)."""
    lines, used = [], 0
    for i, e in enumerate(ev, 1):
        date = e.get("date")
        date = date if isinstance(date, str) and date.strip() else ""
        head = f"[{i}] {e.get('domain') or e.get('outlet') or 'web'}" + (f", {date}" if date else "")
        line = f"{head}: {e['text']}"
        n = count(line)
        if lines and used + n > budget_tokens:
            break
        lines.append(line)
        used += n
    return "\n".join(lines)


def verdict_prompt(claim: str, date: str, evidence: str, order) -> tuple[str, str]:
    opts = "\n".join(f"({L}) {OPTION_TEXT[v]}" for L, v in zip("ABC", order))
    user = (f"Claim: {claim}\n" + (f"Date on the card: {date}\n" if date else "") +
            f"\nEvidence:\n{evidence}\n\nWhich option describes the claim, given only this evidence?\n{opts}\n"
            "Reply with the letter of one option.")
    return user, "Answer: ("


def score_verdict(slm: SLM, claim: str, date: str, ev: list[dict], n_orders: int, budget: int) -> dict:
    """Average P(verdict) over rotated option orders; per-order argmax kept for the stability measures."""
    block = evidence_block(ev, budget, slm.n_tokens)
    probs, picks, first = np.zeros(3), [], []
    orders = ORDERS[:max(1, n_orders)]
    for order in orders:
        user, prefix = verdict_prompt(claim, date, block, order)
        p = slm.letter_probs(slm.render(SYSTEM, user, prefix))
        for i, v in enumerate(order):
            probs[VERDICTS.index(v)] += p[i] / len(orders)
        picks.append(order[int(np.argmax(p))])
        first.append(int(np.argmax(p)) == 0)
    return {"p_supported": probs[0], "p_refuted": probs[1], "p_nee": probs[2], "verdict": VERDICTS[int(np.argmax(probs))],
            "order_picks": "|".join(picks), "order_agree": len(set(picks)) == 1, "first_letter_share": float(np.mean(first)),
            "n_evidence_used": block.count("\n") + 1 if block else 0}


REWRITE_USER = """Text read by OCR from a Bangladeshi news photocard (it may contain spelling errors):
Headline: {title}
{extra}
Tasks:
1. Rewrite the headline as one clear factual claim in the SAME language, fixing obvious OCR spelling errors. Do not add facts.
2. Write two short web search queries in that language with the key names, places, numbers.
3. Translate the claim into English.
Return only JSON: {{"claim": "...", "queries": ["...", "..."], "claim_en": "..."}}"""


def rewrite_prompt(title: str, context: str = "", speaker: str = "", date: str = "") -> str:
    extra = "\n".join(x for x in (f"Speaker: {speaker}" if speaker else "", f"Other text: {context}" if context else "",
                                  f"Date: {date}" if date else "") if x)
    return REWRITE_USER.format(title=title, extra=extra)


def parse_rewrite(s: str) -> dict:
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    raw = m.group(0)
    for cand in (raw, raw.replace("\n", " "), re.sub(r",\s*}", "}", raw)):
        try:
            d = json.loads(cand)
            q = d.get("queries") or []
            return {"claim": str(d.get("claim") or "").strip(),
                    "queries": [str(x).strip() for x in (q if isinstance(q, list) else [q]) if str(x).strip()][:3],
                    "claim_en": str(d.get("claim_en") or "").strip()}
        except Exception:
            continue
    return {}


EXPLAIN_USER = """{body}

Verdict: {verdict}. In at most two sentences, say which evidence item supports or contradicts the claim (cite it as [n]), or why the evidence is not enough."""


# ---------------------------------------------------------------- embedder
class Embedder:
    """Multilingual sentence embeddings (e5: 'query: ' / 'passage: ' prefixes, mean pooling; others: CLS)."""

    def __init__(self, name: str, device, max_len: int = 512, fp16: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name, self.device, self.max_len = name, device, max_len
        self.tok = AutoTokenizer.from_pretrained(name, token=hf_token())
        self.model = AutoModel.from_pretrained(name, token=hf_token()).to(device).eval()
        if fp16 and str(device).startswith("cuda"):
            self.model.half()
        self.e5 = "e5" in name.lower()
        self.torch = torch

    def encode(self, texts: list[str], kind: str = "passage", bs: int = 64) -> np.ndarray:
        torch = self.torch
        pre = (("query: " if kind == "query" else "passage: ") if self.e5 else "")
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok([pre + (t or "") for t in texts[i:i + bs]], padding=True, truncation=True,
                         max_length=self.max_len, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                h = self.model(**b).last_hidden_state.float()
            if self.e5:
                m = b["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                v = h[:, 0]
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def close(self):
        del self.model
        free_gpu()
