# Project rules for Claude

Research project: verify news photocards — (1) is it a photocard, (2) is the card real or fake,
(3) is the news in it real or fake. Full plan: [PLAN.md](PLAN.md). Built phase by phase.

## Architecture (do not break)
- ALL logic lives in the package `src/pcv/` (data, models, train, eval, viz, report, phases).
  - `pcv/data/photocards.py` — shared dataset index (metadata.csv + YOLO labels). Used by every phase.
  - `pcv/phases/phaseN_*.py` — one orchestrator per phase: `prepare / run_* / compare / finalize`.
- `phases/phaseN_*/` holds that phase's THIN notebook + `config.yaml` (+ README).
  Notebook = bootstrap cell + config cell + a few function calls. Never put functions, classes
  or loops (beyond the bootstrap) in a notebook. New logic → a module, then call it.
- Experiment settings go in the phase `config.yaml` or as `overrides={...}` in the config cell.
- Paths: always use `pcv.paths` (`INPUT_DIR`, `WORKING_DIR`, `OUTPUT_DIR`, `RESEARCH_DIR`, `find_input`).
  Never hardcode `/kaggle/...` in modules.
- `outputs/<phase>/` = heavy artefacts (checkpoints, predictions, logs). Git-ignored.
- `research/<phase>/` = curated paper material (tables csv/md/tex, figures png/pdf, metrics json,
  NOTES.md with methodological decisions). Committed. Everything the journal paper needs goes here.
- Dependencies: only libraries preinstalled on Kaggle (torch, timm, torchvision, sklearn, pandas,
  matplotlib, yaml). Extras are `pip install`ed in the notebook bootstrap cell (internet on).

## Research rules
- Thresholds and model selection use VALIDATION metrics; TEST is reported, never optimised on.
- Every model run writes `history.csv` + `metrics.json` + figures; comparisons write leaderboards.
- Runs are cached: a model with existing `metrics.json` is skipped unless `force: true`.
- `is_fake` in metadata.csv is fully determined by the source outlet (confound) — phase 3 must
  evaluate leave-one-source-out, not only the random split.
- No hand-made ground truth (transcribed OCR text, card authenticity or news-verification labels) before
  the final stage of the project: phases 1–4 use only the dataset labels and label-free measures.
- Figures use `pcv.viz.style` (fixed categorical palette order, no dual axes, direct labels).

## Workflow
- Nothing is run on the user's PC. The user runs notebooks on Kaggle (T4×2) and reports back.
  Claude writes code only; be extra careful since it is not executed locally.
- This folder is the git repo (public GitHub: SaifullahMnsur-Again/bangla-photocards-detection-and-verification).
  The Kaggle notebook clones `main` on every run, so code must be pushed before a run (see KAGGLE.md).
- Phase 1 uses only `photocard-or-not-dataset` (own seeded stratified split; no dependency on v1).
- Phase 2 uses `classification-detection-dataset-v1` (its own split, all 11 classes kept). Detectors run as
  subprocesses (`pcv.train.det_worker`, one per GPU); every backend is scored by `pcv.eval.det_metrics`.
- Phase 3 judges how a card LOOKS (design, finishing, editing traces), not which outlet it is: label `is_fake`
  from v1 metadata.csv, its own split; branding-masked views; leave-one-outlet-out next to the given split.
- Phase 4 checks the NEWS (claim from phase-2 `cards.csv`) against web evidence with SLMs (≤ 3B, one 4B reference).
  No news-truth labels yet: verdicts + label-free measures only (decision rate, stability, sensitivity, agreement),
  never accuracy; `is_fake` is a card label, used only descriptively. Searches / pages / verdicts are cached.
1. Edit modules in `src/pcv/`, commit, push.
2. User runs the phase notebook on Kaggle (only the image dataset is attached).
3. User unzips the downloads into the repo root (`research/<phase>` committed; `outputs/<phase>` ignored, incl.
   `notebooks/` = executed notebooks and `outputs/archives/` = zips), commits, shares results / tracebacks
   (`outputs/<phase>/run.log`, `*/error.json`). Photo grids are JPEG, charts PNG+PDF.

## Notes
- GPU quota is limited (~30 h/week). While debugging use `data.debug_fraction` and few epochs.
- Never print or commit API tokens.
- Never add `Co-Authored-By: Claude` or any AI-attribution line to commits, PRs, files or notebooks.
