Table 4. Ablation of TSBA, ImageNet ResNet-50, 200 images, budget 1,000, success at RMSE ≤ 0.05; 95% CI: Wilson interval.

| Variant | Success at RMSE ≤ 0.05 | 95% CI | Failures | Mean queries to success or cap | Median RMSE | Median ℓ2 |
|---|---|---|---|---|---|---|
| TSBA (full) | 168/200 (84.0%) | 78.3–88.4% | 32 | 385 | 0.0243 | 9.42 |
| w/o Projection | 98/200 (49.0%) | 42.2–55.9% | 102 | 637 | 0.0503 | 19.51 |
| w/o Orthogonality | 172/200 (86.0%) | 80.5–90.1% | 28 | 392 | 0.0234 | 9.07 |
| w/o Subspace | 88/200 (44.0%) | 37.3–50.9% | 112 | 718 | 0.0546 | 21.20 |
| 56 × 56 DCT block | 161/200 (80.5%) | 74.5–85.4% | 39 | 461 | 0.0251 | 9.75 |
