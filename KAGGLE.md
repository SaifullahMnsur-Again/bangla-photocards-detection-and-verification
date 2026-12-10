# Running on Kaggle

The code comes from GitHub: the notebook clones the public repo
`SaifullahMnsur-Again/bangla-photocards-detection-and-verification` (branch `main`) on every run.
**Push code changes before running.** The only thing you upload to Kaggle is the image dataset.
The notebook clones only `src/` and `phases/` (sparse checkout), so the size of `research/` never slows a run.

## After a run: where the downloads go (local repo)

Each zip contains `outputs/<phase>/...` and/or `research/<phase>/...` paths. Unzip them **into the repo root**,
so they merge into the planned folders:

| What | Local path | In git? |
|---|---|---|
| `<phase>_results.zip` → `research/<phase>/` | `research/<phase>/` (tables, figures, notes) | **yes**, commit |
| `<phase>_results.zip` → `outputs/<phase>/` | `outputs/<phase>/` (histories, predictions, logs) | no (ignored) |
| `<phase>_models.zip`, `<phase>_parts.zip` | `outputs/<phase>/` (weights, parts) | no (ignored) |
| executed notebook (File → Download) | `outputs/<phase>/notebooks/` | no (ignored, 20–50 MB) |
| the zips themselves (optional) | `outputs/archives/` | no (ignored) |

PowerShell, from the repo root: `tar -xf $HOME\Downloads\phase2_detection_results.zip` (same for the other zips).

## What Kaggle needs (phase 1)

| What | Where |
|---|---|
| Notebook | `phases/phase1_gate/phase1_gate.ipynb` (File → Import Notebook) |
| Dataset (input) | `photocard-or-not-dataset`, your upload, see below |
| Accelerator | GPU T4 ×2 |
| Internet | **On** (GitHub clone, pretrained weights, `pip install onnx onnxruntime`) |

Not needed: the v1 detection dataset, a code dataset, or API keys. The train/val/test split
is made from the two folders (seeded, stratified) and saved to `research/phase1_gate/dataset/gate_splits.csv`.

## One-time: upload the dataset

In this folder (PowerShell; Windows' built-in `tar` writes Linux-safe zips):
```powershell
tar -a -cf photocard-or-not-dataset.zip -C dataset photocard-or-not-dataset
```
Kaggle → **Datasets → New Dataset** → upload the zip → title `photocard-or-not-dataset` →
Private → Create. Kaggle unzips it. The code finds the folder that contains `news_photocard/`
and `non_photocard/`, wherever it is mounted.

## One-time: create the notebook

1. Kaggle → **Code → New Notebook** → **File → Import Notebook** → upload
   `phases/phase1_gate/phase1_gate.ipynb`.
2. Right panel → **Session options**: Accelerator **GPU T4 ×2**, Internet **On**.
3. Right panel → **Add Input** → *Your Work → Datasets* → `photocard-or-not-dataset`.

The notebook itself barely changes. Code changes reach Kaggle through `git push`. Re-import the
notebook only if its cells change (I'll tell you).
**Re-import now:** both notebooks were rewritten in a neutral, public style. The config cell is now
`QUICK_TEST = False` plus an `OVERRIDES = {}` dict (any config key, e.g. `resume_from`, `force`, `viz.progress`).

## Run 1: quick test (about 15–20 minutes, interactive)

Set `QUICK_TEST = True` in the config cell (= `p1.QUICK_TEST`:
`"data.debug_fraction": 0.15, "train.epochs": 2, "eval.bootstrap": 100`).

**Run All**. Check:
- the first cell prints the commit (`code: /kaggle/working/code <hash> <message>`) and 2 GPUs;
- `prepare` prints the cleaning summary (12 label conflicts dropped) and the composition table;
- no `FAILED` lines (a failing model is skipped, the rest continue; its traceback is in
  `outputs/phase1_gate_debug/<tier>/<model>/error.json`).

Debug results go to `*_debug` folders, so they never mix with the real run.

## Run 2: full

1. Set `QUICK_TEST = False` in the config cell.
2. **Save Version → Save & Run All (Commit)**. It runs in the background (12 h limit; expect
   about 1.5–2 h for 8 edge + 8 server models: training plus roughly 1–2 min of inference
   profiling per model).
   To see progress bars in the saved log, put `"viz.progress": "text"` in `OVERRIDES` first.

### How the run uses the hardware (`compute:` in config.yaml)
- Images are decoded **once** (all 4 CPUs in parallel, about 1–2 min), cached at 320 px
  (about 1 GB) and copied to each GPU. Batching and augmentation then run on the GPU, so the
  4 vCPUs no longer hold the GPUs back.
- **Two models train at once, one per T4** (`strategy: parallel_models`). A queue hands the next
  model to whichever GPU is free. Your output shows both models' progress interleaved; every
  line carries the model name.
- CPU/GPU speed measurements, ONNX export and the device-impact test run **after** training, one
  model at a time, so the latency numbers in the paper aren't disturbed by the parallel training.
- Fallbacks: `strategy: dataparallel` (one model over both GPUs), `single`, or
  `gpu_pipeline: false` (classic CPU DataLoader).
3. Download: open the finished version → **Output** tab → `downloads/phase1_gate_results.zip`
   (all tables, figures, histories, metrics, predictions, logs) and, if you want the weights,
   `downloads/phase1_gate_models.zip`.
   In an interactive session the last cell shows the same two files as download links.
4. Unzip `research/phase1_gate/` from the results zip into this repo, then commit and push.

If a run is cut off: add that version's output as an input and put
`"resume_from": "/kaggle/input/<that-notebook>/outputs/phase1_gate"` in `OVERRIDES`.
Finished models are restored and skipped.

## Preferred models
`config.yaml` sets `tiers.edge.preferred: mobilenetv4_small` and `tiers.server.preferred: efficientnet_b3`.
Every model still gets the full statistics. The preferred model is highlighted in every comparison
figure and frozen by `finalize`. The validation-based auto suggestion is still written to
`tables/<tier>_auto_selection.json` and `selection.json`, so the paper can report both.

## Inference statistics (every model, `inference:` in config.yaml)
- **GPU (T4):** latency (median and p90) and throughput at batch 1/8/32/64, fp32 and fp16, plus peak memory.
- **CPU:** run in a separate, fresh process at 1, 2 and 4 threads: median, p90 and p99 latency,
  model load time, first-inference (cold) time, and RAM. A single-core GFLOPS calibration of the host
  is recorded so the numbers can be scaled to other CPUs.
- **ONNX:** fp32 and dynamic int8 size and 1-thread latency, plus agreement with PyTorch on real test images.
- **Device impact (does the gate slow the phone down?):** a simulated foreground app renders
  60 fps "frames" on one CPU core while the gate runs:
  - (a) continuously on the same core (worst case);
  - (b) once per second on the same core (realistic);
  - (c) continuously on another core.

  Reported: app slowdown %, extra dropped frames (jank) %, and gate latency under load.
  `ux_summary` turns these into a plain verdict: response time < 100 ms feels instant and
  < 1 s keeps the user's flow.
- Caveat for the paper: the Kaggle Xeon is faster than a phone CPU. Use the 1-thread numbers and
  `host_gflops_1t` to scale; the relative ranking of the models holds.
- Tables: `tables/<tier>_inference.*`, `tables/<tier>_device_impact.*`; figure: `figures/<tier>_inference.*`.

## Figure layouts
Every statistics figure is saved as the full figure, plus `panels/` variants:
- `__<panel>`: each panel alone;
- `__g2_*`, `__g3_*`, `__g4_*`: groups of 2, 3 (one row) and 4 (2×2).

All are saved as PNG and PDF; pick the layout that fits the venue (`viz.panel_groups`, `viz.pdf`).
In the notebook, every displayed figure is followed by each of its panels on its own (`viz.show_panels`).
Sample grids are larger and less dense: 4 per row, 8 per class, one grid per class plus a combined one.

## What to send back for the verdict
- `research/phase1_gate/tables/edge_leaderboard.md`, `server_leaderboard.md`
- `research/phase1_gate/tables/*_inference.md`, `*_device_impact.md`
- `research/phase1_gate/tables/*_test_accuracy_per_class.csv`
- `research/phase1_gate/tables/*_auto_selection.json`
- any `FAILED` lines / `error.json`

(Or just push `research/phase1_gate/` and tell me; I read it from the repo.)

## Label issues in the dataset (handled automatically, worth fixing at the source)
- **12 images are in both** `news_photocard/` and `non_photocard/` (byte-identical). They're
  dropped (`conflict_policy: drop`) and listed in `research/phase1_gate/dataset/label_conflicts.csv`.
- **85 images in `non_photocard/` are v1 images** that v1 annotates as full-frame photocards
  (e.g. a newspaper page, a satirical "WHAT IF!" card, a talk-show promo). Phase 1 follows the
  photocard-or-not labels. Decide whether the v1 annotation needs updating before phases 2–3.

## Where things end up (`/kaggle/working`)
```
code/                         cloned repo (commit hash recorded in research/.../environment.json)
outputs/phase1_gate/
  gate_index.csv, run.log
  edge/<model>/   best.pt, <model>.onnx, history.csv, predictions.csv, metrics.json
  server/<model>/ ...
  final/{edge,server}/  chosen weights (+ ONNX)
research/phase1_gate/
  README.md (index), NOTES.md (method decisions + caveats), environment.json, config_resolved.yaml
  dataset/   cleaning report, label conflicts, exact splits, composition tables + figures
  tables/    leaderboards (csv/md/tex), all-epoch histories, per-class accuracy, McNemar, auto-selection
  tables/    ... + <tier>_inference, <tier>_device_impact (GPU/CPU/ONNX latency, UX verdict)
  figures/   metric/cost bars, inference, Pareto fronts, validation curves, ROC/PR overlays,
             per-class heatmap; figures/panels/ = solo + 2/3/4-panel layouts
  models/<tier>/<model>/  history, confusion, ROC/PR, calibration, error gallery, Grad-CAM
  final/<tier>/           the chosen model's figures (+ panels/) and comparison/ figures
  selection.json
downloads/  phase1_gate_results.zip, phase1_gate_models.zip
```

---

# Phase 2 — A3 part detection + OCR

## What Kaggle needs

| What | Where |
|---|---|
| Notebook | `phases/phase2_detection/phase2_detection.ipynb` (File → Import Notebook) |
| Dataset (input) | `classification-detection-dataset-v1` (already uploaded). The code finds the folder containing `metadata.csv` and `train/images` |
| Accelerator | GPU T4 ×2 |
| Internet | **On**. Needed for the GitHub clone, `pip install ultralytics transformers easyocr rapidfuzz`, and pretrained weights (Ultralytics, Hugging Face `PekingU/rtdetr_v2_*`, EasyOCR) |

**Re-import the notebook:** it was rewritten (public style; `QUICK_TEST` / `OVERRIDES` config cell; no Tesseract install).

## Defaults
- **Preferred detector: RT-DETR-l** (`detectors.preferred`, 100 epochs, patience 30). All 8 detectors are still
  trained and compared; the validation auto-suggestion is recorded next to the choice.
- **Preferred OCR: EasyOCR** (`ocr.preferred`). Compared engines: EasyOCR greedy vs beam-search decoding, both on the GPU.
  Tesseract (CPU) is an opt-in baseline: add `tesseract` / `tesseract_best` to `ocr.engines` and install
  `apt-get install tesseract-ocr tesseract-ocr-ben` + `pip install pytesseract`.
- **GPU-only inference statistics.** CPU latency is off (`inference.cpu_threads: []`); set e.g. `[1, 4]` to add it.

## Run 1: quick test (about 20 minutes, interactive)

Set `QUICK_TEST = True` in the config cell (= `p2.QUICK_TEST`: 15% of each split, 3 epochs per detector, short
benchmarks, at most 15 OCR crops per class). **Run All**, then check:
- The bootstrap cell prints the commit and 2 GPUs.
- `prepare` prints the cleaning summary and the class table.
- Every detector prints epoch lines (`[yolo11n] epoch 1/3 | ...`). Two models run at once.
- There are no `FAILED` lines. A failing model is skipped. Its log is
  `outputs/phase2_detection_debug/models/<model>/train.log`, plus `train.error.json`.
- `run_ocr` lists every engine. An engine that can't load is skipped with a warning.

## Run 2: full

1. Set `QUICK_TEST = False`.
2. **Save Version → Save & Run All (Commit)**, with `"viz.progress": "text"` in `OVERRIDES` for readable logs.
   Expect about 3.5–4.5 h:
   - training 8 detectors, two at a time: about 3–3.5 h;
   - GPU speed benchmarks: about 5 min;
   - OCR comparison (GPU): a few minutes;
   - part extraction on all 1,453 images: about 5–10 min.

   If a run is cut off, put `"resume_from"` in `OVERRIDES` (same as phase 1). Finished models are skipped.
3. Download from the **Output** tab, or use the last cell's links:
   - `downloads/phase2_detection_results.zip`: research tables/figures/notes, histories, metrics, predictions and logs.
   - `downloads/phase2_detection_models.zip`: best weights of every detector, plus `final/detector/`.
   - `downloads/phase2_detection_parts.zip`: `parts.csv`, `cards.csv` and the crops. Phases 3–4 need this:
     upload it later as a Kaggle dataset.
4. Unzip `research/phase2_detection/` into this repo, then commit and push.

## Re-evaluation of a finished run (no retraining, about 30 min)
Evaluation changes (e.g. `EVAL_VERSION` 2: fixed-class `mAP_common` as the primary metric, Holm-corrected paired
tests, no photocard cap in part extraction) are applied to cached models from their saved predictions:
1. Open the finished version of the notebook → **Add Input → Notebook Output** → add that version's output.
2. `OVERRIDES = {"resume_from": "/kaggle/input/<that-notebook>/outputs/phase2_detection"}`, `QUICK_TEST = False`.
3. Run all. Training and speed benchmarks are skipped (cached), models are re-evaluated, comparison, final
   selection and part extraction are redone (the OCR comparison is cached; part OCR runs again, ~17 min).

## How the run uses the hardware
- Each detector trains in **its own process on one T4**, and two run at once. The notebook tails
  their logs, prints every epoch line, and redraws one live chart (validation mAP and training loss of every
  model in training). When a model finishes, it is evaluated while the other GPU keeps training.
- Speed benchmarks run **after** training, one model at a time, in a fresh process on one T4: params,
  FLOPs, load time, cold first inference, fp32/fp16 latency at batch size 1, batch-16 throughput and GPU memory.
  Timing is end-to-end (preprocess + model + postprocess) on real test images.

## OCR gold text (deferred)
Hand-made ground truth (transcribed OCR text, authenticity and news-verification labels) belongs to the final
stage of the project, so phase 2 reports only label-free OCR measures. The CER/WER code stays in place:
`ocr.gold_template: true` writes a template to transcribe, and `ocr.gold_csv` points at the filled file.

## What to send back
- `research/phase2_detection/tables/detector_leaderboard.md`, `per_class_ap_test.md`, `detector_inference.md`
- `research/phase2_detection/tables/ocr_engines.md`, `ocr_agreement.md`
- `research/phase2_detection/tables/parts_coverage.csv`
- any `FAILED` lines, `*.error.json` or warnings

## Where things end up (`/kaggle/working`)
```
outputs/phase2_detection/
  det_images.csv, det_boxes.csv, run.log
  models/<model>/  best.pt | best_hf/, history.csv, pred_val.csv, pred_test.csv, metrics.json,
                   train.log, profile_*.log/result.json, ultralytics/ (Ultralytics' own plots)
  final/detector/  chosen weights + selection.json (thresholds)
  ocr/             per-engine OCR results on ground-truth test crops
  parts/           parts.csv, cards.csv, crops/<split>/*.jpg, parts_meta.json
research/phase2_detection/
  dataset/   cleaning report, dropped boxes, duplicate images, class statistics, co-occurrence,
             dataset figures, box-centre heatmaps, ground-truth samples, class examples
  tables/    detector leaderboard, per-class AP (+ CIs), inference, paired bootstrap, OCR tables, parts coverage
  figures/   accuracy bars, per-class heatmap, Pareto (GPU latency), curves, speed, OCR, parts
             (figures/panels/ = solo + 2/3/4-panel layouts)
  models/<model>/  history, per-class AP, PR curves, confidence curves, confusion, AP by size,
                   random + hardest test galleries, per_image_errors.csv
  ocr/       ocr_gallery.html (crop + every engine's text)
  parts/     parts_gallery.html
  final/detector/  the chosen detector's figures + comparison/
  NOTES.md, selection.json, environment.json, config_resolved.yaml
```

# Phase 3 — A4i: does the card look real or fake?

## What Kaggle needs

| What | Where |
|---|---|
| Notebook | `phases/phase3_authenticity/phase3_authenticity.ipynb` (File → Import Notebook) |
| Dataset (input) | `classification-detection-dataset-v1` (same upload as phase 2) |
| Accelerator | GPU T4 ×2 |
| Internet | **On** (GitHub clone, pretrained weights for EfficientNet / ConvNeXt / DINOv2 / SigLIP) |

| Phase-2 output (optional input) | **Add Input → Notebook Output →** the finished phase-2 notebook: its `parts/parts.csv` gives the RT-DETR + EasyOCR features. Without it those features are skipped (logged) |

The branding boxes and part crops come from the dataset's own box labels.

## Run 1: quick test (about 15 minutes, interactive)
1. Import the notebook, attach the dataset, set GPU T4 ×2 and Internet on.
2. In the config cell set `QUICK_TEST = True` (20 % of the data, 2 epochs, 2 epochs per LOSO fold).
3. Run all. Results go to `outputs/phase3_authenticity_debug/` and `research/phase3_authenticity_debug/`,
   never mixed with the real run.
4. Send back `outputs/phase3_authenticity_debug/run.log` and any `error.json`.

## Run 2: full (about 2–3 hours)
`QUICK_TEST = False`, then **Save Version → Save & Run All (Commit)**. Download the zips from the version's Output tab
and unzip them into the repo root (see the table at the top).

## What runs
- **13 models** on the dataset split, two at a time (one per T4): EfficientNet-B0 + MLP on the whole card and on the
  branding-masked card, EfficientNetV2-S (512 px) and ConvNeXt-T on the masked card, native-resolution SRM patches,
  card + part-crop fusion, DINOv2-B and SigLIP-B embeddings + MLP, design features + gradient boosting
  (all features, without encoding/size, finishing quality only, element-level only), plus the multi-scale
  EfficientNet-B0 + MLP (4 stages, avg + max pooled) on the masked card.
- **Leave-one-outlet-out:** 9 models × 5 outlets, 15 epochs per fold (the 4 feature models take seconds).
- Speed (GPU fp16, batch 1 and 32) for every model, one at a time after training.

## What to send back
- `research/phase3_authenticity/tables/auth_leaderboard.md`, `loso_pooled.md`, `loso_folds.md`, `auth_pairwise_effects.md`
- `research/phase3_authenticity/dataset/design_feature_auc_train.md`
- any `FAILED` lines, `error.json` or warnings from `outputs/phase3_authenticity/run.log`

## Where things end up (`/kaggle/working`)
```
outputs/phase3_authenticity/
  auth_images.csv, run.log
  models/<model>/   best.pt | head.pt + head_norm.npz | model.joblib, history.csv, predictions.csv, metrics.json
  loso/<model>/<outlet>/   the same per leave-one-outlet-out fold
  embeddings/       frozen DINOv2 / SigLIP features (reused by every fold)
  final/model/      chosen weights + selection.json (threshold)
research/phase3_authenticity/
  dataset/   composition, outlets, design-feature separability, samples, model-input views
  tables/    leaderboard (+ CIs), McNemar, per-outlet accuracy, masking effect, LOSO folds / pooled
  figures/   metric bars, cost, Pareto, ROC/PR, validation curves, branding attention, LOSO
  models/<model>/  history, confusion, ROC/PR, calibration, errors, Grad-CAM, feature importance
  final/model/, NOTES.md, selection.json, environment.json, config_resolved.yaml
```

# Phase 4 — A4ii: is the news in the card true?

## What Kaggle needs

| What | Where |
|---|---|
| Notebook | `phases/phase4_factcheck/phase4_factcheck.ipynb` (File → Import Notebook) |
| Phase-2 output (**required** input) | **Add Input → Notebook Output →** the finished phase-2 notebook: its `parts/cards.csv` is the OCR text of every card |
| Dataset (input) | `classification-detection-dataset-v1` (only for card thumbnails in the gallery) |
| Accelerator | GPU T4 ×2 |
| Internet | **On** (GitHub clone, web search, page fetching, Hugging Face models) |
| Secret (optional) | `HF_TOKEN` (Add-ons → Secrets) for gated models (Llama-3.2-3B; accept the licence on Hugging Face first). Never printed |

## Run 1: quick test (about 30–45 minutes, interactive)
1. Import the notebook, attach the phase-2 output and the dataset, GPU T4 ×2, Internet on.
2. `QUICK_TEST = True` (15 % of the test cards). Every model is still downloaded and loaded once, so loading problems
   show up here.
3. Results go to `outputs/phase4_factcheck_debug/` and `research/phase4_factcheck_debug/`.
4. Send back `outputs/phase4_factcheck_debug/run.log` and any `models/*/error.json`.

## Run 2: test split (about 2–3 hours)
`QUICK_TEST = False`, **Save & Run All (Commit)**. Search is the slow, rate-limited part (about 20 searches per card,
throttled per backend); verdicts take a few minutes per model. Download `phase4_factcheck_results.zip` and
`phase4_factcheck_cache.zip`.

## Run 3: all cards with the chosen configuration
Set `OVERRIDES = {"data.splits": ["train", "val", "test"], "run_models": ["<chosen>"], "preferred": "<chosen>",
"resume_from": "<path of the previous output>/outputs/phase4_factcheck"}` (attach the previous version's output as an
input); cached searches, pages and verdicts are reused.

## What to send back
- `research/phase4_factcheck/tables/fc_leaderboard.md`, `fc_sensitivity.md`, `fc_retrieval_summary.md`,
  `fc_search_backends.md`, `fc_rewrite_summary.md`, `fc_qr_check_by_outlet.md`, `fc_kappa.md`
- `research/phase4_factcheck/final/gallery.html` (open in a browser: claims, evidence and verdicts)
- warnings / errors from `outputs/phase4_factcheck/run.log`, any `models/*/error.json`

## Where things end up (`/kaggle/working`)
```
outputs/phase4_factcheck/
  claims.csv, search_hits.csv, passages.csv, evidence.csv, run.log
  cache/search, cache/pages     every search result and fetched page (zipped separately)
  rewrite/<model>.csv           SLM rewrites (claim, queries, English)
  models/<model>/               verdicts.csv (one row per card × flow × evidence set), metrics.json | error.json
  final/                        verdicts.csv, explanations.json, selection.json
research/phase4_factcheck/
  dataset/   claims per outlet (usable claim, parsed date, QR, language)
  tables/    leaderboard, sensitivity, kappa, retrieval, search backends, rewrite, QR check, verdicts by card label
  figures/   claims, retrieval, verdict shares, stability, kappa, verdicts by card label
  final/     final verdicts, gallery.html;  NOTES.md, selection.json, environment.json, config_resolved.yaml
```
