"""YAML config loading with deep-merge overrides.

    cfg = load_config("phases/phase1_gate/config.yaml", {"train.epochs": 2})
    cfg.train.epochs  -> 2
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import REPO_ROOT


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def to_dict(self) -> dict:
        return _plain(self)


def _wrap(x: Any) -> Any:
    if isinstance(x, dict):
        return Cfg({k: _wrap(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_wrap(v) for v in x]
    return x


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def deep_merge(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand_dotted(over: dict) -> dict:
    """{"train.epochs": 3} -> {"train": {"epochs": 3}}"""
    out: dict = {}
    for k, v in over.items():
        if isinstance(v, dict):
            v = _expand_dotted(v)
        parts = k.split(".")
        cur = out
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        if isinstance(v, dict) and isinstance(cur.get(parts[-1]), dict):
            cur[parts[-1]] = deep_merge(cur[parts[-1]], v)
        else:
            cur[parts[-1]] = v
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> Cfg:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if overrides:
        data = deep_merge(data, _expand_dotted(overrides))
    cfg = _wrap(data)
    cfg["_source"] = str(p)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(cfg), f, sort_keys=False, allow_unicode=True)
