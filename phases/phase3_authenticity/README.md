# Phase 3 — A4i photocard authenticity (looks real / fake)

Does a news photocard **look** real or fake? Design quality, finishing, typography and layout, editing and
re-compression traces. Label: `is_fake` in `classification-detection-dataset-v1/metadata.csv`, the dataset's own split.

| Step | Call | Output |
|---|---|---|
| Data | `p3.prepare(cfg)` | cleaning (shared with phase 2), input views, design features, dataset figures |
| Models | `p3.run_models(ctx)` | every model on the dataset split, 2 at a time (one per T4), speed benchmarks |
| LOSO | `p3.run_loso(ctx)` | leave-one-outlet-out retraining of `loso.models` |
| Compare | `p3.compare(ctx)` | leaderboard + CIs, McNemar (Holm), per-outlet accuracy, branding attention, masking effect, LOSO |
| Final | `p3.finalize(ctx, model="preferred")` | chosen model (config / auto / name) |

**Models** (`config.yaml → models`): EfficientNet-B0 + MLP (whole card and branding-masked), EfficientNetV2-S at 512 px,
ConvNeXt-T, native-resolution patches with SRM noise residuals, card + part-crop fusion, frozen DINOv2-B / SigLIP-B
+ MLP, design-quality features + gradient boosting.

**Not reading the brand:** the masked views grey out the outlet's name, logo, URL and QR code (`data.branding`).
The masked vs unmasked pair and the Grad-CAM share on the branding show how much a model relies on it.

**Generalisation:** in this dataset every outlet is entirely real or entirely fake, so leave-one-outlet-out is reported
next to the dataset split: it tests whether the learned cues carry over to an outlet never seen in training.

**Status: done** (full run 2026-12-10). Final model `effb0_mlp_masked`: test accuracy 97.7 %, balanced accuracy 97.2 %,
ROC-AUC 0.998 (TN 129, FP 0, FN 5, TP 85). Leave-one-outlet-out is below chance for every model (pooled AUC ≤ 0.40),
so the scores hold for the five dataset outlets only. Details and follow-up: [research NOTES](../../research/phase3_authenticity/NOTES.md).
