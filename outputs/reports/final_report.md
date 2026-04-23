# Final evaluation report

Study region: bbox lat [49.0, 61.0], lon [-11.0, 3.0].
Test pixels (spatial blocks): **85,007**.

| Model | Overall acc | Macro-F1 | Macro-IoU |
| --- | --- | --- | --- |
| random_forest | 0.684 | 0.529 | 0.389 |
| hist_gradient_boosting | 0.675 | 0.469 | 0.350 |
| unet | 0.584 | 0.370 | 0.261 |

## Per-class IoU (U-Net)

| class id | label | IoU |
| --- | --- | --- |
| 0 | bare soil | 0.000 |
| 1 | needleleaf evergreen, temperate | 0.205 |
| 2 | needleleaf evergreen, boreal | 0.115 |
| 5 | broadleaf evergreen, temperate | 0.405 |
| 7 | broadleaf deciduous, temperate | 0.394 |
| 8 | broadleaf deciduous, boreal | 0.489 |
| 11 | broadleaf deciduous shrub, boreal | 0.000 |
| 12 | C3 grass, arctic | 0.269 |
| 13 | C3 grass | 0.370 |
| 14 | C4 grass | 0.000 |
| 15 | crop | 0.621 |