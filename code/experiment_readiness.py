"""Validate that experiment_config.json contains no unresolved run requirements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CONFIG = Path(__file__).with_name("experiment_config.json")


def unresolved(value: Any, path: str = "") -> list[str]:
    missing: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            if child is None:
                missing.append(child_path)
            else:
                missing.extend(unresolved(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            missing.extend(unresolved(child, f"{path}[{index}]"))
    return missing


def validate(config: dict[str, Any]) -> list[str]:
    missing = unresolved(config)
    if config.get("status") != "ready":
        missing.append("status (set to ready only after all fields and hashes are frozen)")
    for key in ("step_fraction", "estimation_samples", "estimation_probe_fraction",
                "relative_tolerance", "warm_start_margin", "max_invalid_candidate_retries",
                "max_failed_rounds"):
        if config.get("tsba", {}).get(key) is None:
            missing.append(f"tsba.{key}")
    if config.get("initialization", {}).get("initial_sigma") is None:
        missing.append("initialization.initial_sigma")
    if config.get("initialization", {}).get("max_attempts") is None:
        missing.append("initialization.max_attempts")
    if config.get("runtime", {}).get("python") is None:
        missing.append("runtime.python")
    return sorted(set(missing))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    missing = validate(config)
    if missing:
        print("NOT READY: unresolved configuration fields:")
        for item in missing:
            print(f"  - {item}")
        print("No full experiment should be launched until these fields are frozen.")
        return 2
    print("READY: all required configuration fields are populated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
