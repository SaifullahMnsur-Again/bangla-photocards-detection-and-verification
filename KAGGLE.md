# Running on Kaggle

The code comes from GitHub: the notebook clones the public repo
`SaifullahMnsur-Again/bangla-photocards-detection-and-verification` (branch `main`) on every run.
**Push code changes before running.** The only thing you upload to Kaggle is the image dataset.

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
**Re-import now:** the final-selection cell changed (`finalize(ctx, edge="preferred", server="preferred")`).

## Run 1: debug (about 15–20 minutes, interactive)

The config cell ships with the debug line **on**:
`"data.debug_fraction": 0.15, "train.epochs": 2, "eval.bootstrap": 100`.

**Run All**. Check:
- the first cell prints the commit (`code: /kaggle/working/code <hash> <message>`) and 2 GPUs;
- `prepare` prints the cleaning summary (12 label conflicts dropped) and the composition table;
- no `FAILED` lines (a failing model is skipped, the rest continue; its traceback is in
  `outputs/phase1_gate_debug/<tier>/<model>/error.json`).

Debug results go to `*_debug` folders, so they never mix with the real run.

## Run 2: full

1. Comment out the debug line in the config cell.
2. **Save Version → Save & Run All (Commit)**. It runs in the background (12 h limit; expect
   about 1.5–2 h for 8 edge + 8 server models: training plus roughly 1–2 min of inference
   profiling per model).
   To see progress bars in the saved log, add `"viz.progress": "text"` to the config cell first.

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

If a run is cut off: add that version's output as an input and set
`"resume_from": "/kaggle/input/<that-notebook>/outputs/phase1_gate"` in the config cell.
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
| Internet | **On**. Needed for the GitHub clone, `pip install ultralytics transformers easyocr pytesseract rapidfuzz`, `apt-get install tesseract-ocr tesseract-ocr-ben`, and pretrained weights (Ultralytics, Hugging Face `PekingU/rtdetr_v2_*`, EasyOCR, tessdata_best) |

## Run 1: debug (about 30 minutes, interactive)

The config cell ships with the debug line **on**: 15% of each split, 3 epochs per detector, short
benchmarks, and at most 15 OCR crops per class. **Run All**, then check:
- The bootstrap cell prints the commit, 2 GPUs, and `ben` in Tesseract's language list.
- `prepare` prints the cleaning summary and the class table.
- Every detector prints epoch lines (`[yolo11n] epoch 1/3 | ...`). Two models run at once.
- There are no `FAILED` lines. A failing model is skipped. Its log is
  `outputs/phase2_detection_debug/models/<model>/train.log`, plus `train.error.json`.
- `run_ocr` lists every engine. An engine that can't load is skipped with a warning.

## Run 2: full

1. Comment out the debug line. Optionally set `"detectors.preferred"` / `"ocr.preferred"`.
2. **Save Version → Save & Run All (Commit)**, adding `"viz.progress": "text"` for readable logs.
   Expect about 3.5–4.5 h:
   - training 8 detectors, two at a time: about 3 h;
   - speed benchmarks: about 20 min;
   - OCR comparison: about 10 min;
   - part extraction on all 1,453 images: about 10 min.

   If a run is cut off, set `"resume_from"` (same as phase 1). Finished models are skipped.
3. Download from the **Output** tab, or use the last cell's links:
   - `downloads/phase2_detection_results.zip`: research tables/figures/notes, histories, metrics, predictions and logs.
   - `downloads/phase2_detection_models.zip`: best weights of every detector, plus `final/detector/`.
   - `downloads/phase2_detection_parts.zip`: `parts.csv`, `cards.csv` and the crops. Phases 3–4 need this:
     upload it later as a Kaggle dataset.
4. Unzip `research/phase2_detection/` into this repo, then commit and push.

## How the run uses the hardware
- Each detector trains in **its own process on one T4**, and two run at once. The notebook tails
  their logs, prints every epoch line, and redraws one live chart (validation mAP and training loss of every
  model in training). When a model finishes, it is evaluated while the other GPU keeps training.
- Speed benchmarks run **after** training, one model at a time, in fresh processes: GPU fp32/fp16
  at batch size 1 plus batch-16 throughput, then CPU with 1 and 4 threads and all GPUs hidden. Timing is
  end-to-end (preprocess + model + postprocess) on real test images.

## OCR gold text (optional, recommended for the paper)
`run_ocr` writes `research/phase2_detection/ocr/gold/ocr_gold_template.csv`: 20 crops per class, with
each engine's output as a suggestion, plus the crop images.
1. Open the template in Excel (it is UTF-8 with a BOM, so Bengali shows correctly) and fill `gold_text` with the exact text.
2. Save it as `research/phase2_detection/ocr/ocr_gold.csv` (CSV UTF-8).
3. Commit, push, and re-run only `p2.run_ocr(ctx)`. OCR results are cached, so this takes seconds. It then
   reports CER/WER per engine and class, and the suggestion switches to the engine with the lowest CER.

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
  figures/   accuracy bars, per-class heatmap, Pareto (GPU/CPU), curves, speed, OCR, parts
             (figures/panels/ = solo + 2/3/4-panel layouts)
  models/<model>/  history, per-class AP, PR curves, confidence curves, confusion, AP by size,
                   random + hardest test galleries, per_image_errors.csv
  ocr/       ocr_gallery.html (crop + every engine's text), gold/ (template + crops)
  parts/     parts_gallery.html
  final/detector/  the chosen detector's figures + comparison/
  NOTES.md, selection.json, environment.json, config_resolved.yaml
```
