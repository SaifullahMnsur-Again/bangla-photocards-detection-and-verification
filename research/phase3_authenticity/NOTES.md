
## Design features

Groups (pcv/data/authenticity.py): encoding = file size, dimensions and JPEG settings (how the file was exported, largely an outlet / platform fingerprint); pixel = whole-card finishing (sharpness, noise, JPEG blockiness, colourfulness, flat-area share, palette size); part_quality = finishing of each element (photo, headline, text, date, ad, speaker, outlet name, logo) relative to the whole card, error-level analysis (re-save at JPEG quality 90) and the spread of sharpness / ELA across elements, at native resolution; layout = position and size of every annotated part; detector = phase-2 RT-DETR confidence and count per element; ocr = phase-2 EasyOCR confidence and character statistics of the non-branding elements. Element features use the annotated boxes; detector / OCR features use phase-2 predictions (found). The phase-2 detector was trained on the train split, so its train-split outputs are optimistic; val and test outputs are genuine predictions. Gradient-boosting variants use subsets of the groups to show which kind of cue carries the decision; permutation importance is summed per element and per group.

## Task and data

Question: does a photocard LOOK real or fake — design quality, finishing, editing traces and other visual inconsistencies. Label: is_fake from classification-detection-dataset-v1/metadata.csv (1 = fake), the dataset's own train/val/test split. Image cleaning and de-duplication are shared with phase 2 (1 within-split and 0 cross-split duplicate images removed, dataset/duplicate_images.csv).

| split   |   real |   fake |
|:--------|-------:|-------:|
| test    |    129 |     90 |
| train   |    637 |    384 |
| val     |    127 |     85 |

## Branding masking

Masked views fill the annotated boxes of [source, source_logo, url, qr_code] with the ImageNet mean colour before resizing, so a model cannot read the outlet's name, logo, URL or QR code and has to judge the design itself. Masked vs unmasked runs of the same model measure how much a model relies on branding. In deployment the same boxes come from the phase-2 detector. Grad-CAM mass inside the branding boxes is reported per model.

## Evaluation protocol

Given split: thresholds at max F1 on validation, applied to test; test metrics with 95 % bootstrap CIs; McNemar tests vs the highlighted model with Holm correction. Leave-one-outlet-out (LOSO): every outlet in turn is removed from training and validation and becomes the test set; the other outlets' train+test images train the model, their validation images choose the epoch and threshold. Each held-out outlet contains a single class, so per-fold accuracy is reported (= recall on a fake outlet, specificity on a real one) and ROC-AUC / balanced accuracy are computed on the predictions pooled over all folds. The given split shares outlets between train and test; LOSO measures whether the learned cues transfer to an outlet never seen in training.

## Results and status (run 2026-12-10, full run, phase marked complete)

Final model: effb0_mlp_masked (EfficientNet-B0 + MLP, branding masked, 384 px; preferred in config; the validation auto-suggestion srm_patches_effb0 has the identical test confusion matrix). Threshold 0.896 (max F1 on validation).

Given split, test (n = 219; 129 real, 90 fake): TN 129, FP 0, FN 5, TP 85. Accuracy 0.977, balanced accuracy 0.972 [0.946, 0.994], precision 1.000, recall 0.944, F1 0.971 [0.943, 0.994], MCC 0.954, ROC-AUC 0.998 [0.993, 1.000], ECE 0.026; 4.3 M parameters, 10.8 ms per card (T4, fp16, batch 1). The 5 errors are fake cards scored real (Anwar TV 1/42, Delhi Star 4/48). Twelve of thirteen models reach 0.95–0.98 balanced accuracy; none differs significantly from the final model (McNemar, Holm) except DINOv2-B (0.80). Masking lowers the Grad-CAM lift on the branding boxes from 1.53 (unmasked) to 0.88.

Known limitation (to report in the paper): leave-one-outlet-out fails for every model. Pooled AUC 0.003–0.40, i.e. below chance; held-out fake outlets are scored real and two of three held-out real outlets are scored fake (only RTV transfers). Because is_fake is constant within each outlet, the given-split scores measure recognition of the five outlets' designs, not forgery cues that transfer to new outlets. Gradient boosting on layout / finishing statistics alone (design_gbm_noenc) reaches test AUC 0.999, which supports this reading. Phase 3 is accepted as is for building the pipeline; a meaningful test needs impersonation cards (fake cards of the same outlets as the genuine ones). Planned follow-up: per-outlet template-consistency scoring, synthetic same-outlet forgeries, and a small set of real impersonation cards for evaluation.
