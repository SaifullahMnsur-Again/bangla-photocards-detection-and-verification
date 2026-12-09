
## Gate dataset and cleaning

Source: photocard-or-not-dataset (3613 files: {0: 1819, 1: 1794}, 1 = photocard). Exact duplicates detected by MD5. 12 images appear under BOTH labels (policy: drop; listed in dataset/label_conflicts.csv); 93 within-class duplicates removed; 3496 clean images.

Split: seeded (seed 42) train/val/test [0.7, 0.15, 0.15], stratified by label; exact assignment in dataset/gate_splits.csv.

Composition:

| origin        |   train |   val |   test |   total |
|:--------------|--------:|------:|-------:|--------:|
| non_photocard |    1207 |   259 |    258 |    1724 |
| photocard     |    1240 |   266 |    266 |    1772 |
| TOTAL         |    2447 |   525 |    524 |    3496 |
