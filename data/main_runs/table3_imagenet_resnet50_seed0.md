Table 3. Main comparison, imagenet resnet50, seed 0: 200 images, budget 1,000 queries, success at RMSE ≤ 0.05; 95% CI: Wilson interval.

| Attack | Success at RMSE ≤ 0.05 | 95% CI | Failures | Mean queries to success or cap | Median RMSE | Median ℓ2 |
|---|---|---|---|---|---|---|
| TSBA (ours) | 168/200 (84.0%) | 78.3–88.4% | 32 | 385 | 0.0243 | 9.42 |
| Boundary Attack | 34/200 (17.0%) | 12.4–22.8% | 166 | 875 | 0.1069 | 41.47 |
| HSJA | 60/200 (30.0%) | 24.1–36.7% | 140 | 809 | 0.0720 | 27.92 |
| QEBA | 140/200 (70.0%) | 63.3–75.9% | 60 | 595 | 0.0312 | 12.11 |
| GeoDA | 132/200 (66.0%) | 59.2–72.2% | 68 | 607 | 0.0365 | 14.16 |
| SurFree | 138/200 (69.0%) | 62.3–75.0% | 62 | 555 | 0.0335 | 13.00 |
| Triangle Attack | 132/200 (66.0%) | 59.2–72.2% | 68 | 448 | 0.0331 | 12.83 |
