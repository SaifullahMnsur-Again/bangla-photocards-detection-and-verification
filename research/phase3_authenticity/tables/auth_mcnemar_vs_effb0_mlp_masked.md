| model_a          | model_b             |   a_right_b_wrong |   a_wrong_b_right |   p_value |   p_holm |
|:-----------------|:--------------------|------------------:|------------------:|----------:|---------:|
| effb0_mlp_masked | effb0_mlp           |                 5 |                 1 |    0.2188 |        1 |
| effb0_mlp_masked | effb0_ms_mlp_masked |                 3 |                 0 |    0.25   |        1 |
| effb0_mlp_masked | effv2s_masked_hr    |                 7 |                 4 |    0.5488 |        1 |
| effb0_mlp_masked | convnext_t_masked   |                 5 |                 1 |    0.2188 |        1 |
| effb0_mlp_masked | srm_patches_effb0   |                 2 |                 2 |    1      |        1 |
| effb0_mlp_masked | fusion_effb0        |                 4 |                 2 |    0.6875 |        1 |
| effb0_mlp_masked | dinov2_b_mlp        |                38 |                 2 |    0      |        0 |
| effb0_mlp_masked | siglip_b_mlp        |                 3 |                 4 |    1      |        1 |
| effb0_mlp_masked | design_gbm          |                 2 |                 3 |    1      |        1 |
| effb0_mlp_masked | design_gbm_noenc    |                 4 |                 5 |    1      |        1 |
| effb0_mlp_masked | quality_gbm         |                 2 |                 3 |    1      |        1 |
| effb0_mlp_masked | element_gbm         |                 2 |                 1 |    1      |        1 |