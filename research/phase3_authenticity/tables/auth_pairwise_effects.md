| model_a          | model_b             | metric                 |        a |        b |   delta_b_minus_a |
|:-----------------|:--------------------|:-----------------------|---------:|---------:|------------------:|
| effb0_mlp        | effb0_mlp_masked    | test_roc_auc           |   0.9991 |   0.9978 |           -0.0013 |
| effb0_mlp        | effb0_mlp_masked    | test_balanced_accuracy |   0.95   |   0.9722 |            0.0222 |
| effb0_mlp        | effb0_mlp_masked    | loso_pooled_auc        |   0.2592 |   0.2742 |            0.015  |
| effb0_mlp        | effb0_mlp_masked    | loso_pooled_bal_acc    |   0.1823 |   0.1999 |            0.0176 |
| effb0_mlp        | effb0_mlp_masked    | cam_branding_mass      |   0.0573 |   0.0331 |           -0.0242 |
| effb0_mlp_masked | effb0_ms_mlp_masked | test_roc_auc           |   0.9978 |   0.9956 |           -0.0022 |
| effb0_mlp_masked | effb0_ms_mlp_masked | test_balanced_accuracy |   0.9722 |   0.9556 |           -0.0167 |
| effb0_mlp_masked | effb0_ms_mlp_masked | loso_pooled_auc        |   0.2742 |   0.3238 |            0.0496 |
| effb0_mlp_masked | effb0_ms_mlp_masked | loso_pooled_bal_acc    |   0.1999 |   0.2408 |            0.0409 |
| effb0_mlp_masked | effb0_ms_mlp_masked | cam_branding_mass      |   0.0331 |   0.0229 |           -0.0101 |
| design_gbm       | design_gbm_noenc    | test_roc_auc           |   0.9995 |   0.9987 |           -0.0008 |
| design_gbm       | design_gbm_noenc    | test_balanced_accuracy |   0.9811 |   0.9845 |            0.0034 |
| design_gbm       | design_gbm_noenc    | loso_pooled_auc        |   0.003  |   0.0036 |            0.0006 |
| design_gbm       | design_gbm_noenc    | loso_pooled_bal_acc    |   0.1683 |   0.0347 |           -0.1336 |
| design_gbm       | design_gbm_noenc    | cam_branding_mass      | nan      | nan      |          nan      |