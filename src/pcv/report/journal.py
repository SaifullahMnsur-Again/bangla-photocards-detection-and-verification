"""Writes curated, paper-ready material into research/<phase>/.

research/<phase>/
    README.md              auto-generated index + narrative notes
    environment.json       hardware / library versions
    config_resolved.yaml   exact config used
    dataset/               dataset statistics (json + tables) and figures
    tables/                leaderboards as CSV / Markdown / LaTeX
    figures/               PNG (+PDF) figures
    models/<name>/         per-model history.csv, metrics.json, figures
    selection.json         which model was chosen and why
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pandas as pd

from ..utils import environment_report, save_json


class Journal:
    def __init__(self, root: Path):
        self.root = Path(root)
        for d in ("dataset", "tables", "figures", "models"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def path(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def table(self, df: pd.DataFrame, name: str, sub: str = "tables", floatfmt: int = 4, index: bool = False) -> Path:
        """CSV (full precision) + Markdown + LaTeX (rounded) of the same table."""
        base = self.path(sub, name)
        df.to_csv(base.with_suffix(".csv"), index=index)
        r = df.copy()
        num = r.select_dtypes("number").columns
        r[num] = r[num].round(floatfmt)
        try:
            base.with_suffix(".md").write_text(r.to_markdown(index=index), encoding="utf-8")
        except ImportError:  # tabulate missing
            base.with_suffix(".md").write_text(r.to_string(index=index), encoding="utf-8")
        try:
            base.with_suffix(".tex").write_text(r.to_latex(index=index, escape=True), encoding="utf-8")
        except Exception:
            pass
        return base.with_suffix(".csv")

    def json(self, obj, name: str, sub: str = "") -> Path:
        p = self.path(sub, name if name.endswith(".json") else name + ".json") if sub else self.path(
            name if name.endswith(".json") else name + ".json")
        save_json(obj, p)
        return p

    def environment(self) -> None:
        env = environment_report()
        env["written_at"] = _dt.datetime.now().isoformat(timespec="seconds")
        self.json(env, "environment")

    def note(self, heading: str, text: str) -> None:
        """Append a narrative note (methods decisions, caveats) to NOTES.md."""
        p = self.path("NOTES.md")
        if p.exists() and f"## {heading}\n" in p.read_text(encoding="utf-8"):
            return  # idempotent across re-runs / resumes
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"\n## {heading}\n\n{text.strip()}\n")

    def write_index(self, title: str, intro: str = "") -> Path:
        """Regenerate README.md listing every artefact in the folder."""
        lines = [f"# {title}", "", intro.strip(), "",
                 f"_Generated {_dt.datetime.now():%Y-%m-%d %H:%M}_", ""]
        for sub in ("dataset", "tables", "figures", "models"):
            files = sorted(p for p in (self.root / sub).rglob("*") if p.is_file() and p.suffix != ".pdf")
            if not files:
                continue
            lines += [f"## {sub}/", ""]
            for f in files:
                rel = f.relative_to(self.root).as_posix()
                lines.append(f"- [{rel}]({rel})")
            lines.append("")
        p = self.root / "README.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p
