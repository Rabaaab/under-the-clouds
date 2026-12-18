# Burn-scar run: burnscar_run1 (20261218_0052 UTC)

Settings: epochs 40, batch 8, lr 0.0003, crop 256; GPU: Tesla T4

Best validation IoU 0.7968 at epoch 34

NBR cut-off (fitted on train): -0.14999999999999925; U-Net cut-off (tuned on valid): 0.6

## test (264 scenes)

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| baseline_nbr | 0.460 | 0.630 | 0.724 | 0.557 |
| unet_0.5 | 0.790 | 0.883 | 0.865 | 0.901 |
| unet_tuned | 0.790 | 0.883 | 0.877 | 0.889 |

## test_new_tiles (70 scenes)

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| baseline_nbr | 0.401 | 0.572 | 0.671 | 0.499 |
| unet_0.5 | 0.778 | 0.875 | 0.886 | 0.865 |
| unet_tuned | 0.776 | 0.874 | 0.897 | 0.852 |

