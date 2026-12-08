# TSBA: Tangent Subspace Boundary Attack

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24555803.svg)](https://doi.org/10.5281/zenodo.24555803)

Code and data for the paper

> L. Fan, A. S. Mohd Khairuddin, H. Liu, Q. Qin, K. B. Hasikin and C. S. Chan,
> "Tangent Subspace Boundary Attack for query-efficient decision-based black-box adversarial examples",
> submitted to *Scientific Reports* (revision, 2026).

TSBA is an untargeted, decision-based (hard-label) attack. At each iteration it estimates a search
direction at the current adversarial example from a fixed number of sign queries, using probe
directions drawn from a low-frequency DCT subspace and made orthogonal to the current perturbation,
steps along this direction, checks that the candidate is still adversarial, and returns it to the
decision boundary by a warm-started binary search. This repository contains the implementation of
TSBA, our reimplementations of the six baselines (Boundary Attack, HSJA, QEBA-F, GeoDA, SurFree,
Triangle Attack) in one query-counting framework, the frozen experiment configuration, and the data
generated in the study: dataset splits and image lists, calibration records and per-image attack
records, with the tables and figures of the paper.

Archived on Zenodo: <https://doi.org/10.5281/zenodo.24555803> (all versions; version 2.1.0 is the one
that accompanies the revised manuscript. Versions v1.0.0 and 2.0.0 contain the code of the original
submission).

## Repository layout

```
code/                       Python source, exactly as used for the paper's runs (see "Code revision")
  tsba.py                   TSBA (Section 3 of the paper)
  subspace.py               orthonormal channel-wise DCT subspace; full-space Gaussian ablation
  baselines.py              Boundary Attack, HSJA, QEBA-F, GeoDA, SurFree, Triangle Attack
  query_oracle.py           per-image query counter; every model evaluation is charged
  initialization.py         shared, seeded initial adversarial example
  attack_factory.py         builds each attack and ablation variant for the runner
  experiment_runner.py      runs one attack on one image list and writes per-image JSONL records
  prepare_datasets.py       builds the calibration/evaluation splits
  select_from_prepared.py   selects the first 200 correctly classified images per target and seed
  calibrate_tsba.py         54-setting calibration grid on the calibration split
  freeze_calibration.py     writes the chosen settings into experiment_config.json
  make_paper_outputs.py     tables, paired bootstrap and figures from the per-image records
  generate_qualitative_figure.py   Figure 4 from saved adversarial images
  experiment_config.json    frozen protocol and settings (Table 3 of the paper)
  tests/                    unit tests
run_main_on_gpushare.sh     runs all main experiments and builds the tables and figures
requirements.txt            pinned Python packages
data/
  splits/                   the four split folders, the selected image lists and the pilot image list
  calibration/              per-image calibration records and the chosen settings, per dataset
  main_runs/                per-image records of all attacks (all_records.jsonl.gz), tables, figures
  figure4/                  records and image list of the qualitative comparison (Figure 4)
```

`code/` also contains the one-image harness checks (`smoke_*.py`) and earlier helper scripts
(`select_images.py`, `plot_results.py`, `figure4_from_smoke.py`, `select_cifar10.py`,
`run_success_vs_queries_imagenet.py`, `run_ablation_imagenet.py`). Several of them are imported by the
main pipeline, and all are kept so that the code is byte-identical to the version that produced the
results.

## Where each result of the paper comes from

| Paper | File |
|---|---|
| Table 3 (attack settings) | `code/experiment_config.json` (`tsba.per_dataset`, `attacks.baseline_implementation.settings`) |
| Table 4 (main comparison) | `data/main_runs/table3_imagenet_resnet50_seed0.md`, `table3_cifar10_cifar10_resnet20_seed0.md`; seeds 1 and 2: `table3_imagenet_resnet50_seed{1,2}.md` |
| Paired differences (Section 4.2) | `data/main_runs/paired_*.csv`, `summary.json` |
| Table 5 (ablation) | `data/main_runs/table4_ablation.md` |
| Fig. 2a, 2b (query–distortion) | `data/main_runs/fig3a_imagenet_query_distortion.pdf`, `fig3b_cifar10_query_distortion.pdf` |
| Fig. 3 (success vs queries) | `data/main_runs/fig4_imagenet_success_vs_queries.pdf` |
| Fig. 4 (qualitative) | `data/figure4/figure4_qualitative.png` |
| Calibration (Section 4.1) | `data/calibration/<dataset>/<target>/calibration_table.md`, `chosen_settings.json` |

The file names come from `make_paper_outputs.py`, which numbers tables and figures as in an earlier
draft; the table above gives the numbering of the paper.

## Data

**Not included.** ImageNet (ILSVRC-2012) images may not be redistributed under the ImageNet terms of
access, so no image, preprocessed image array, initial adversarial example or adversarial image is
included; this applies to CIFAR-10 as well, which is available from its authors. Obtain:

- the ILSVRC-2012 validation images and development kit (`ILSVRC2012_devkit_t12.tar.gz`) from
  <https://www.image-net.org/download.php> (registration required);
- CIFAR-10, Python version, from <https://www.cs.toronto.edu/~kriz/cifar.html>.

**Included** (released under CC BY 4.0, see `LICENSE-DATA`):

- `data/splits/<dataset>-{calibration,evaluation}/`: `index.csv` (ImageNet: file name, class and
  SHA-256 of each source file; CIFAR-10: test-set index and class), `labels.npy`, the seeded candidate
  orders `candidate_order_seed*.npy`, `split_summary.json` (split rule, package versions, SHA-256 of
  the generated arrays), and the selected image lists `selected/seed*/<target>.csv` with their
  summaries. The ImageNet pool is a 1,000-image subset of the validation set with one image per class
  (150 calibration and 850 evaluation images); CIFAR-10 is split into 1,000 calibration and 9,000
  evaluation images. `cifar10-evaluation/excluded.csv` lists the test image used in a preliminary
  run, which is never selected. `imagenet_pilot_images.txt` lists the ten ImageNet images used in
  preliminary runs, which were assigned to the calibration split.
- `data/calibration/`: one record per calibration image and grid setting (`records.jsonl`), the
  ranked grid (`calibration_table.*`) and the chosen settings (`chosen_settings.json`).
- `data/main_runs/all_records.jsonl.gz`: one JSON record per attack, image and seed (6,400 records),
  with the query counts (initialization, attack, verification), the query–distortion curve, the final
  RMSE and ℓ2, the label of the returned example verified outside the budget, the success at RMSE
  0.01, 0.05 and 0.1, and the attack settings.
- `data/figure4/`: the records and image list of the qualitative comparison.

## Installation

Python 3.11 and the packages in `requirements.txt` (PyTorch 2.3.0, torchvision 0.18.0, NumPy 1.26.4,
SciPy 1.13.1, Matplotlib 3.9.0):

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The paper's runs used an NVIDIA GeForce RTX 4090 with full FP32 inference (TF32 disabled) and
deterministic cuDNN kernels; `code/prepared_targets.py` sets these options.

## Reproducing the tables and figures from the released records

No GPU or dataset is needed for this step:

```bash
mkdir -p /tmp/tsba_records && gunzip -c data/main_runs/all_records.jsonl.gz > /tmp/tsba_records/all_records.jsonl
python code/make_paper_outputs.py --runs /tmp/tsba_records --out /tmp/tsba_paper
```

`/tmp/tsba_paper/` then contains the tables, paired comparisons and figures listed above; the tables,
paired comparisons and `summary.json` are identical to those in `data/main_runs/`.

## Reproducing the experiments

Run all commands from the repository root.

1. **Splits.** Put the 1,000 ImageNet validation images listed in the `filename` column of
   `data/splits/imagenet-calibration/index.csv` and `data/splits/imagenet-evaluation/index.csv` into
   one folder (`<wnid>/ILSVRC2012_val_*.JPEG`), then

   ```bash
   python code/prepare_datasets.py --imagenet-root <imagenet-subset> \
       --devkit <ILSVRC2012_devkit_t12.tar.gz> --cifar-root <cifar-10-batches-py> \
       --dataset-dir dataset --pilot-manifests data/splits/imagenet_pilot_images.txt
   cp data/splits/cifar10-evaluation/excluded.csv dataset/cifar10-evaluation/
   ```

   Compare `dataset/*/index.csv` and the SHA-256 values in `dataset/*/split_summary.json` with
   `data/splits/` to check that your splits are identical.
2. **Image selection** (first 200 correctly classified images per target and seed):

   ```bash
   python code/select_from_prepared.py imagenet --models resnet50
   python code/select_from_prepared.py cifar10 --factory cifar10_resnet20_factory:factory --target cifar10_resnet20
   ```

   The resulting `dataset/*/selected/seed*/<target>.csv` should match `data/splits/`.
3. **Calibration** (optional; the frozen result is already in `code/experiment_config.json`):

   ```bash
   python code/calibrate_tsba.py imagenet --target resnet50
   python code/calibrate_tsba.py cifar10 --factory cifar10_resnet20_factory:factory --target cifar10_resnet20
   python code/freeze_calibration.py
   ```

4. **Main experiments, ablation, tables and figures:**

   ```bash
   bash run_main_on_gpushare.sh            # --limit N for a quick test on N images per list
   ```

   Records go to `results/runs/`, tables and figures to `results/paper/`. The script was written for
   our cloud GPU host: its final step uploads the results with the host's `oss` tool and only prints
   a warning where that tool is absent; `--shutdown` switches the machine off afterwards.
5. **Unit tests:** `cd code && python -m unittest discover -s tests -t .` (also run by step 4).

### Protocol in brief

Every attack starts from the same seeded initial adversarial example per image, whose queries are
charged to every attack; every model evaluation counts towards the budget of 1,000 queries per image;
an attack succeeds on an image if its returned example is misclassified (verified once more outside
the budget) and has RMSE ≤ τ (τ = 0.05 primary; 0.01 and 0.1 as sensitivity analyses); failures stay
in the denominator; success rates have Wilson 95% intervals; and TSBA–baseline differences are
evaluated with a paired bootstrap over images (2,000 resamples). TSBA's settings were calibrated once
per dataset on the calibration split and frozen before the evaluation runs.

### Code revision

Every record carries `attack_revision`, the first 12 hexadecimal digits of the SHA-256 of
`cat code/*.py`. The released code gives the revision of all records in `data/`:

```bash
echo "bundle-$(cat code/*.py | sha256sum | cut -c1-12)"    # bundle-024134aa9f6b
```

## Licence

Code: MIT (`LICENSE`). Data in `data/`: CC BY 4.0 (`LICENSE-DATA`). The datasets used in the study
remain under their own terms.

## Citation

See `CITATION.cff`. Please cite the paper and the Zenodo record of the version you use.
