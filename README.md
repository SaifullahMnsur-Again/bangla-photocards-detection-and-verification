# Photocard Verification

Is a news photocard (Bangla/English social-media news card) real, and is its news real?

```
image ──► A1 edge gate ──► A2 server gate ──► A3 detect parts + OCR ──┬─► A4i card authenticity (looks real/fake)
         (on device)       (is it a card?)     (title, source, date…) └─► A4ii fact check (search + SLM)
                                                                              │
                                     A5 verdict: real/fake card × real/fake news, or uncertain ◄┘
```

| Phase | Component | Folder | Status |
|---|---|---|---|
| 1 | A1 edge gate + A2 server gate | [phases/phase1_gate](phases/phase1_gate) | done |
| 2 | A3 part detection + OCR (en/bn) | [phases/phase2_detection](phases/phase2_detection) | done |
| 3 | A4i photocard authenticity | [phases/phase3_authenticity](phases/phase3_authenticity) | done (results on the given split; fails on unseen outlets, see [NOTES](research/phase3_authenticity/NOTES.md)) |
| 4 | A4ii news fact-checking (search + SLM ≤3B) | [phases/phase4_factcheck](phases/phase4_factcheck) | code ready |
| 5 | End-to-end pipeline | [phases/phase5_pipeline](phases/phase5_pipeline) | planned |

## Layout

```
src/pcv/                shared library (all logic)
  paths.py config.py utils.py
  data/      photocards.py (dataset index, used by all phases), gate.py (phase 1), detection.py (phase 2)
  models/    classifiers.py (timm factory, profiling), detectors.py (ultralytics + HF RT-DETRv2 backends)
  train/     classifier.py (AMP, early stopping, history), det_hf.py (RT-DETRv2 loop),
             det_worker.py + det_runner.py (one detector process per GPU, live progress)
  eval/      metrics.py (classification), inference.py (CPU/GPU/device impact), det_metrics.py (COCO mAP),
             ocr.py (EasyOCR on GPU; optional Tesseract; agreement, CER/WER)
  viz/       style.py panels.py plots.py det_plots.py live.py gradcam.py
  report/    journal.py (writes paper material to research/)
  phases/    phase1_gate.py ...
phases/<phase>/         thin notebook + config.yaml per phase
research/<phase>/       paper-ready tables, figures, metrics, NOTES.md   (committed)
outputs/<phase>/        checkpoints, predictions, logs                  (git-ignored)
dataset/                local copy of the data                          (git-ignored)
tests/                  optional pytest checks
```

## Data

**`photocard-or-not-dataset`** (phases 1 / A1–A2): `news_photocard/` 1,794 and `non_photocard/` 1,819 images, no
predefined split. Sources: the five v1 outlets, plus Facebook collections (phase-1 / phase-2) of other pages and groups.
12 images sit in both folders (conflicts, dropped by default). 85 `non_photocard` images are v1 images that v1 annotates as photocards.

**`classification-detection-dataset-v1`** (phases 2–4): 1,453 photocards, train/val/test = 1022/212/219.

* `metadata.csv` (`image_id, split, is_fake`). `is_fake` is the authenticity label (894 real / 559 fake).
  Each source outlet has one label only (real: jamuna-tv, rtv, daily-star; fake: anwar-tv, delhi-star).
  See the confound note in CLAUDE.md.
* YOLO labels, 11 classes: `source, source_logo, image, title, text, date, url, ad, photocard, qr_code, speaker`.

## Running

Everything runs on Kaggle (T4×2): the notebook clones this repo from GitHub; only the image dataset is uploaded.
Step-by-step: [KAGGLE.md](KAGGLE.md).
