"""Create fixed-cohort success and distortion curves from attack JSONL records."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


# Fixed colours per attack so every figure in the paper uses the same palette;
# unknown names fall back to matplotlib's cycle.
ATTACK_COLORS = {
    "TSBA": "#d62728",
    "Boundary Attack": "#ff7f0e", "HSJA": "#2ca02c", "QEBA": "#9467bd",
    "QEBA-F": "#9467bd", "QEBA-S": "#c5b0d5", "GeoDA": "#8c564b",
    "SurFree": "#e377c2", "Triangle Attack": "#17becf",
}


def snapshot_at(record: dict, budget: int) -> float | None:
    history = record.get("query_curve", [])
    eligible = [h for h in history if int(h["base_model_evaluations"]) <= budget]
    if not eligible:
        return None
    return float(eligible[-1]["rmse"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="combined per-image JSONL file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rmse-threshold", type=float, default=0.05)
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=[100, 250, 500, 1000, 2000, 5000, 10000],
                        help="query budgets at which curves are evaluated")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    records = [r for r in records if r.get("dataset") == args.dataset
               and r.get("target") == args.target and r.get("seed") == args.seed]
    if not records:
        raise SystemExit("no records matched dataset/target/seed")
    attacks: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        attacks[str(row["attack"])].append(row)
    budgets = sorted(args.budgets)
    summary_rows = []
    curve_data = {}
    for attack, rows in sorted(attacks.items()):
        curve_data[attack] = {}
        for budget in budgets:
            per_image = [snapshot_at(row, budget) for row in rows]
            finite = [x for x in per_image if x is not None]
            successes = sum(x is not None and x <= args.rmse_threshold for x in per_image)
            curve_data[attack][budget] = {
                "median": median(finite) if finite else float("nan"),
                "n_rmse": len(finite),
                "success_rate": successes / len(rows),
                "successes": successes,
            }
            summary_rows.append({
                "attack": attack, "budget": budget, "n_fixed": len(rows),
                "n_rmse_available": len(finite), "median_best_rmse": curve_data[attack][budget]["median"],
                "successes": successes, "success_rate": curve_data[attack][budget]["success_rate"],
                "rmse_threshold": args.rmse_threshold,
            })
    with (args.out_dir / "curve_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for attack in sorted(attacks):
        medians = [curve_data[attack][budget]["median"] for budget in budgets]
        ax.plot(budgets, medians, marker="o", label=attack)
    ax.set_xscale("log")
    ax.set_xlabel("Target-model forward evaluations per image")
    ax.set_ylabel("Median best RMSE among examples with an available state")
    ax.set_title(f"Query-distortion, {args.target}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "query_distortion.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for attack in sorted(attacks):
        rates = [curve_data[attack][budget]["success_rate"] for budget in budgets]
        ax.plot(budgets, rates, marker="o", markersize=4, markerfacecolor="white",
                color=ATTACK_COLORS.get(attack),
                linewidth=2.2 if attack.upper().startswith("TSBA") else 1.6, label=attack)
    cohort_size = len(next(iter(attacks.values())))
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Target-model forward evaluations per image (log scale)")
    ax.set_ylabel(f"Full-cohort success rate (n = {cohort_size})")
    ax.set_title(f"Success at RMSE \u2264 {args.rmse_threshold:g}, {args.target}")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "success_vs_queries.png", dpi=220)
    plt.close(fig)
    print(f"Saved figures under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
