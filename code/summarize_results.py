"""Summarize JSONL per-image attack records without dropping failures."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def bootstrap_mean_ci(values: list[float], seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    return percentile(means, 0.025), percentile(means, 0.975)


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (Section 4.1)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(records: list[dict]) -> dict:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        key = (row.get("dataset"), row.get("target"), row.get("attack"), row.get("seed"),
               row.get("budget"))
        groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        n = len(rows)
        for threshold in (0.01, 0.05, 0.1):
            outcomes = [bool(r.get("success_by_rmse_threshold", {}).get(str(threshold), False)) for r in rows]
            rate = sum(outcomes) / n if n else 0.0
            low, high = wilson_ci(sum(outcomes), n)
            finite = [float(r["final_rmse"]) for r in rows if r.get("final_rmse") is not None]
            finite_l2 = [float(r["final_l2"]) for r in rows if r.get("final_l2") is not None]
            queries = [int(r.get("reported_queries_to_outcome_by_threshold", {}).get(
                str(threshold), r.get("total_base_evaluations", 0))) for r in rows]
            output.append({
                "dataset": key[0], "target": key[1], "attack": key[2], "seed": key[3],
                "budget": key[4], "success_rate_ci95_method": "wilson",
                "median_l2_all_rows": median(finite_l2) if finite_l2 else None,
                "threshold_rmse": threshold, "n": n, "successes": sum(outcomes),
                "success_rate": rate, "success_rate_ci95": [low, high],
                "median_rmse_all_rows": median(finite) if finite else None,
                "mean_base_evaluations_including_failures": sum(queries) / n if n else None,
                "failures": n - sum(outcomes),
            })
    pairs: dict[tuple, dict[str, dict[str, bool]]] = defaultdict(dict)
    for row in records:
        outcomes = row.get("success_by_rmse_threshold", {})
        sample_key = f"{row.get('seed')}::{row.get('image_id')}"
        group = (row.get("dataset"), row.get("target"), row.get("seed"), float(row.get("budget", 0)))
        for threshold in (0.01, 0.05, 0.1):
            key = group + (threshold,)
            pairs[key].setdefault(sample_key, {})[str(row.get("attack"))] = bool(outcomes.get(str(threshold), False))

    paired = []
    for key, sample_rows in sorted(pairs.items(), key=lambda item: str(item[0])):
        complete = [r for r in sample_rows.values() if "tsba" in r]
        if not complete:
            continue
        methods = sorted({method for r in complete for method in r if method != "tsba"})
        for method in methods:
            aligned = [(int(r["tsba"]), int(r[method])) for r in complete if method in r]
            if not aligned:
                continue
            deltas = [left - right for left, right in aligned]
            low, high = bootstrap_mean_ci(deltas, seed=int(key[-1] * 1000) + len(method))
            paired.append({
                "dataset": key[0], "target": key[1], "seed": key[2], "budget": key[3],
                "threshold_rmse": key[4], "comparison": f"tsba-minus-{method}",
                "n_paired": len(aligned), "mean_success_rate_difference": sum(deltas) / len(deltas),
                "paired_difference_ci95": [low, high],
            })
    return {"per_attack": output, "paired_comparisons": paired}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    result = summarize(records)
    text = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
