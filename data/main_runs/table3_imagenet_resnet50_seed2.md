Table 3. Main comparison, imagenet resnet50, seed 2: 200 images, budget 1,000 queries, success at RMSE ≤ 0.05; 95% CI: Wilson interval.

| Attack | Success at RMSE ≤ 0.05 | 95% CI | Failures | Mean queries to success or cap | Median RMSE | Median ℓ2 |
|---|---|---|---|---|---|---|
| TSBA (ours) | 171/200 (85.5%) | 80.0–89.7% | 29 | 400 | 0.0251 | 9.73 |
| Boundary Attack | 26/200 (13.0%) | 9.0–18.4% | 174 | 911 | 0.1171 | 45.44 |
| HSJA | 59/200 (29.5%) | 23.6–36.2% | 141 | 846 | 0.0769 | 29.82 |
| QEBA | 137/200 (68.5%) | 61.8–74.5% | 63 | 609 | 0.0314 | 12.19 |
| GeoDA | 124/200 (62.0%) | 55.1–68.4% | 76 | 652 | 0.0396 | 15.37 |
| SurFree | 121/200 (60.5%) | 53.6–67.0% | 79 | 597 | 0.0365 | 14.14 |
| Triangle Attack | 123/200 (61.5%) | 54.6–68.0% | 77 | 479 | 0.0386 | 14.96 |
