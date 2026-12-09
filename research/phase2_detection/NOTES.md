
## Detection dataset and cleaning

Source: classification-detection-dataset-v1 (1453 images, 11 part classes, YOLO labels), its own train/val/test split is kept. Box cleaning: 5 degenerate boxes (< 2.0 px wide or high, e.g. zero-area labels) and 1 duplicate boxes (same class, IoU > 0.95) dropped, 0 boxes clipped to the image (dataset/dropped_boxes.csv). Image duplicates (MD5): 1 within a split removed, 0 across splits (drop: a later-split copy of an earlier-split image is removed so test never contains a training image; dataset/duplicate_images.csv). 0 images carry an EXIF rotation.

| class       |   train_instances |   val_instances |   test_instances |   n_small |   n_medium |   n_large |
|:------------|------------------:|----------------:|-----------------:|----------:|-----------:|----------:|
| source      |              1002 |             208 |              213 |         0 |          1 |      1422 |
| source_logo |                 5 |               2 |                1 |         0 |          0 |         8 |
| image       |               931 |             183 |              186 |         0 |          1 |      1299 |
| title       |               974 |             208 |              213 |         0 |          1 |      1394 |
| text        |               303 |              60 |               62 |         0 |          0 |       425 |
| date        |               844 |             170 |              178 |         0 |        272 |       920 |
| url         |              1478 |             294 |              289 |         0 |        184 |      1877 |
| ad          |               613 |             127 |              127 |         1 |          2 |       864 |
| photocard   |              1107 |             239 |              248 |         0 |          0 |      1594 |
| qr_code     |               191 |              50 |               46 |         0 |          0 |       287 |
| speaker     |                48 |               9 |                7 |         0 |          0 |        64 |

## Evaluation protocol

One evaluator for every backend (pcv/eval/det_metrics.py, COCO protocol re-implemented in numpy): predictions at confidence >= 0.001, top 100 per image and class, greedy matching to the best unmatched ground truth, AP = mean interpolated precision at 101 recall points, mAP50:95 = mean over IoU .50:.05:.95 and over classes with ground truth. AP by size uses COCO pixel-area buckets (small < 32², medium < 96²). Boxes are compared in pixels. Per-class confidence thresholds maximise F1 at IoU .5 on VALIDATION and are applied unchanged to TEST (precision / recall / F1 / confusion matrix). 95% CIs: image-level bootstrap; model differences: paired bootstrap on the same resampled images. Model selection uses validation only. mAP_common excludes classes with < 20 test instances.

## OCR comparison

Engines ['easyocr', 'easyocr_beam'] read the ground-truth crops of the test split for classes ['source', 'title', 'text', 'date', 'url', 'ad', 'speaker'] (crop padded by 0.04 of the box size, crops < 48 px high upscaled). This isolates OCR quality from detection errors. Without transcriptions we report speed, empty-output rate, engine confidence, script mix and inter-engine agreement (1 − normalised Levenshtein distance, NFC-normalised, whitespace collapsed). CER/WER need hand-checked text: ocr/gold/ocr_gold_template.csv (fill gold_text, save as UTF-8, set ocr.gold_csv). Matplotlib cannot shape Bengali, so OCR text is reviewed in ocr/ocr_gallery.html.

## Part extraction for phases 3-4

Detector rtdetr_l (val-chosen per-class thresholds, class-wise NMS IoU 0.6) and OCR engine easyocr were run on every image of ['train', 'val', 'test']. outputs/<phase>/parts/parts.csv has one row per detected part (box, confidence, crop file, OCR text, decoded QR), cards.csv one row per card (text per class). Crops of ['photocard'] are not saved (the box is). Coverage vs ground truth: tables/parts_coverage.csv. NOTE: the train split was seen by the detector, so its coverage is optimistic.
