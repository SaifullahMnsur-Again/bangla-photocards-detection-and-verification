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

## Run 1: debug (about 10 minutes, interactive)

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
   well under 1.5 h for 8 edge + 7 server models).
   To see progress bars in the saved log, add `"viz.progress": "text"` to the config cell first.

### How the run uses the hardware (`compute:` in config.yaml)
- Images are decoded **once** (all 4 CPUs in parallel, about 1–2 min), cached at 320 px
  (about 1 GB) and copied to each GPU. Batching and augmentation then run on the GPU, so the
  4 vCPUs no longer hold the GPUs back.
- **Two models train at once, one per T4** (`strategy: parallel_models`). A queue hands the next
  model to whichever GPU is free. Your output shows both models' progress interleaved; every
  line carries the model name.
- CPU/GPU speed measurements and ONNX export run **after** training, one model at a time, so
  the latency numbers in the paper aren't disturbed by the parallel training.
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

## What to send back for the verdict
- `research/phase1_gate/tables/edge_leaderboard.md`, `server_leaderboard.md`
- `research/phase1_gate/tables/*_test_accuracy_per_origin.csv`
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
  tables/    leaderboards (csv/md/tex), all-epoch histories, per-origin accuracy, McNemar, auto-selection
  figures/   metric/cost bars, Pareto fronts, validation curves, ROC/PR overlays, per-origin heatmap
  models/<tier>/<model>/  history, confusion, ROC/PR, calibration, error gallery, Grad-CAM
  final/<tier>/           the chosen model's figures
  selection.json
downloads/  phase1_gate_results.zip, phase1_gate_models.zip
```
