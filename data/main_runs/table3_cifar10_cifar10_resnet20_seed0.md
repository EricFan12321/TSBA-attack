Table 3. Main comparison, cifar10 cifar10_resnet20, seed 0: 200 images, budget 1,000 queries, success at RMSE ≤ 0.05; 95% CI: Wilson interval.

| Attack | Success at RMSE ≤ 0.05 | 95% CI | Failures | Mean queries to success or cap | Median RMSE | Median ℓ2 |
|---|---|---|---|---|---|---|
| TSBA (ours) | 199/200 (99.5%) | 97.2–99.9% | 1 | 144 | 0.0151 | 0.84 |
| Boundary Attack | 172/200 (86.0%) | 80.5–90.1% | 28 | 444 | 0.0284 | 1.57 |
| HSJA | 196/200 (98.0%) | 95.0–99.2% | 4 | 169 | 0.0091 | 0.50 |
| QEBA | 195/200 (97.5%) | 94.3–98.9% | 5 | 207 | 0.0190 | 1.05 |
| GeoDA | 193/200 (96.5%) | 93.0–98.3% | 7 | 279 | 0.0175 | 0.97 |
| SurFree | 199/200 (99.5%) | 97.2–99.9% | 1 | 77 | 0.0095 | 0.53 |
| Triangle Attack | 130/200 (65.0%) | 58.2–71.3% | 70 | 412 | 0.0440 | 2.44 |
