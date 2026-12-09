# Phase 2 — A3 photocard part detection + OCR

Detect the 11 parts of a news photocard, crop them, read their text (Bengali + English), and store
crops + text for phases 3–4.

| Step | Call | Output |
|---|---|---|
| Data | `p2.prepare(cfg)` | box cleaning, duplicate check, class statistics + figures, YOLO export |
| Detectors | `p2.run_detectors(ctx)` | 8 detectors trained 2 at a time (one per T4, separate processes), live epoch lines + chart, shared evaluation, speed benchmarks |
| Compare | `p2.compare(ctx)` | leaderboard, per-class AP heatmap, paired bootstrap, Pareto, speed |
| Final | `p2.finalize(ctx, detector="preferred")` | chosen detector (config / auto / name) |
| OCR | `p2.run_ocr(ctx)` | EasyOCR (greedy vs beam search, GPU) on ground-truth test crops; HTML gallery; gold template |
| Parts | `p2.extract_parts(ctx, ocr="preferred")` | `outputs/phase2_detection/parts/{parts.csv, cards.csv, crops/}` |

**Detectors** (`config.yaml → detectors.models`): YOLO11 n/s/m, YOLO11s @960 px, YOLOv8s, RT-DETR-l
(Ultralytics), RT-DETRv2 r18/r50 (Hugging Face). Add or remove rows freely.

**Evaluation:** one COCO-style evaluator for every backend (`src/pcv/eval/det_metrics.py`):
- mAP50:95, mAP50 and mAP75, per class and by object size;
- precision, recall, F1 and a confusion matrix at per-class confidence thresholds chosen on validation;
- bootstrap CIs, and paired bootstrap differences between models.

**OCR without transcriptions** reports speed, empty-output rate, confidence, Bengali share and
agreement between engines. To get CER/WER:
1. Fill `gold_text` in `research/phase2_detection/ocr/gold/ocr_gold_template.csv`.
2. Save it as `research/phase2_detection/ocr/ocr_gold.csv` (UTF-8).
3. Push, and re-run `run_ocr`.
