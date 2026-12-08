Table 3. Main comparison, imagenet resnet50, seed 1: 200 images, budget 1,000 queries, success at RMSE ≤ 0.05; 95% CI: Wilson interval.

| Attack | Success at RMSE ≤ 0.05 | 95% CI | Failures | Mean queries to success or cap | Median RMSE | Median ℓ2 |
|---|---|---|---|---|---|---|
| TSBA (ours) | 164/200 (82.0%) | 76.1–86.7% | 36 | 420 | 0.0239 | 9.28 |
| Boundary Attack | 25/200 (12.5%) | 8.6–17.8% | 175 | 920 | 0.1182 | 45.86 |
| HSJA | 60/200 (30.0%) | 24.1–36.7% | 140 | 856 | 0.0769 | 29.84 |
| QEBA | 132/200 (66.0%) | 59.2–72.2% | 68 | 649 | 0.0353 | 13.70 |
| GeoDA | 113/200 (56.5%) | 49.6–63.2% | 87 | 675 | 0.0434 | 16.83 |
| SurFree | 124/200 (62.0%) | 55.1–68.4% | 76 | 610 | 0.0394 | 15.28 |
| Triangle Attack | 133/200 (66.5%) | 59.7–72.7% | 67 | 448 | 0.0362 | 14.03 |
