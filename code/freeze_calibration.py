"""Write the calibrated TSBA settings into experiment_config.json and mark it ready.

Reads chosen_settings.json written by calibrate_tsba.py for each dataset, stores the
ImageNet values as the top-level tsba settings and both datasets under
tsba.per_dataset, then sets status = "ready" if experiment_readiness passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiment_readiness import validate

HERE = Path(__file__).resolve().parent
FIELDS = ("step_fraction", "estimation_samples", "estimation_probe_fraction",
          "relative_tolerance", "warm_start_margin", "max_invalid_candidate_retries",
          "max_failed_rounds")


def load_choice(path: Path) -> dict:
    chosen = json.loads(path.read_text())
    values = {k: chosen["tsba_params"][k] for k in FIELDS}
    values["dct_ratio"] = float(chosen["dct_ratio"])
    values["calibration_source"] = {
        "file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "target": chosen["target"], "n_images": chosen["n_images"],
        "chosen_config": chosen["chosen_config"]}
    if chosen.get("created_utc"):
        values["calibration_source"]["created_utc"] = chosen["created_utc"]
    return values


def main() -> int:
    root = HERE.parent / "results" / "calibration"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "experiment_config.json")
    p.add_argument("--imagenet", type=Path, default=root / "imagenet" / "resnet50" / "chosen_settings.json")
    p.add_argument("--cifar10", type=Path, default=root / "cifar10" / "cifar10_resnet20" / "chosen_settings.json")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    per = {}
    for name, path in (("imagenet", a.imagenet), ("cifar10", a.cifar10)):
        if not path.exists():
            raise SystemExit(f"missing {path}: run calibrate_tsba.py {name} first")
        per[name] = load_choice(path)
    tsba = config["tsba"]
    for k in FIELDS:
        tsba[k] = per["imagenet"][k]
    tsba["dct_ratio"] = per["imagenet"]["dct_ratio"]
    tsba["per_dataset"] = per
    tsba["settings_source"] = ("calibrated once per dataset on the calibration split "
                               "(calibrate_tsba.py), frozen by freeze_calibration.py")
    config["status"] = "ready"
    missing = validate(config)
    if missing:
        config["status"] = "blocked_until_assets_and_method_parameters_are_locked"
        a.config.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        raise SystemExit("still not ready: " + ", ".join(missing))
    a.config.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    for name, v in per.items():
        print(f"{name}: " + ", ".join(f"{k}={v[k]}" for k in FIELDS + ("dct_ratio",)))
    print(f"config frozen and marked ready: {a.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
