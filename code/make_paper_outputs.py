"""Combine per-run JSONL files and produce the manuscript tables and figures.

Inputs : results/runs/**/*.jsonl   (one file per dataset/target/attack/seed/budget)
Outputs: results/paper/
  all_records.jsonl          combined, de-duplicated per-image records
  summary.json               per-attack summaries (Wilson CIs) + paired bootstrap
  table3_<ds>_<target>_seed<S>.md/.csv   main comparison at the 1,000-query budget
  paired_<ds>_<target>_seed<S>.csv       TSBA minus each baseline, paired bootstrap
  table4_ablation.md/.csv    ablation, ImageNet ResNet-50, seed 0, 1,000 queries
  fig3a_imagenet_query_distortion.png/.pdf   median best RMSE vs queries (1,000 budget)
  fig3b_cifar10_query_distortion.png/.pdf    median best RMSE vs queries (CIFAR-10)
  fig4_imagenet_success_vs_queries.png/.pdf  success at RMSE <= 0.05 vs queries
Failures stay in every denominator; queries to success are charged at the budget.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from summarize_results import summarize, wilson_ci

ROOT = Path(__file__).resolve().parents[1]
MAIN = ["tsba", "boundary_attack", "hsja", "qeba", "geoda", "surfree", "triangle_attack"]
ABL = ["tsba", "tsba_no_projection", "tsba_no_tangent", "tsba_no_subspace", "tsba_dct56"]
LABEL = {"tsba": "TSBA (ours)", "boundary_attack": "Boundary Attack", "hsja": "HSJA",
         "qeba": "QEBA", "geoda": "GeoDA", "surfree": "SurFree",
         "triangle_attack": "Triangle Attack", "tsba_no_projection": "w/o Projection",
         "tsba_no_tangent": "w/o Orthogonality", "tsba_no_subspace": "w/o Subspace",
         "tsba_dct56": "56 × 56 DCT block"}
ABL_LABEL = dict(LABEL, tsba="TSBA (full)")
COLOR = {"tsba": "#d62728", "boundary_attack": "#ff7f0e", "hsja": "#2ca02c",
         "qeba": "#9467bd", "geoda": "#8c564b", "surfree": "#e377c2",
         "triangle_attack": "#17becf"}
STYLE = {"tsba": "-", "boundary_attack": ":", "hsja": "--", "qeba": "-.",
         "geoda": "--", "surfree": "-.", "triangle_attack": ":"}
PRIMARY = 0.05
NO_START = {"no_initial_adversarial", "initial_not_adversarial"}


def combine(run_dir: Path) -> list[dict]:
    latest: dict[tuple, dict] = {}
    for path in sorted(run_dir.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r["dataset"], r["target"], r["attack"], r["seed"], r["budget"], str(r["image_id"]))
            latest[key] = r
    # An image without a valid shared start (none found, or the cached start is no
    # longer adversarial) is a failure of every attack on that image.
    bad = {(k[0], k[1], k[3], k[4], k[5]) for k, r in latest.items()
           if r.get("failure_reason") in NO_START}
    for k, r in latest.items():
        if (k[0], k[1], k[3], k[4], k[5]) in bad and r.get("failure_reason") not in NO_START:
            latest[k] = dict(r, success_by_rmse_threshold={t: False for t in r["success_by_rmse_threshold"]},
                             reported_queries_to_outcome_by_threshold={
                                 t: r["budget"] for t in r["reported_queries_to_outcome_by_threshold"]},
                             query_curve=[], final_rmse=None, final_l2=None,
                             failure_reason="no_valid_shared_start")
    if bad:
        print(f"  images without a valid shared start (failure for every attack): "
              f"{sorted({(b[0], b[4]) for b in bad})}")
    return list(latest.values())


def select(records, **kw):
    return [r for r in records if all(r.get(k) == v for k, v in kw.items())]


def table_rows(records, attacks, labels, budget):
    rows = []
    for attack in attacks:
        recs = [r for r in records if r["attack"] == attack]
        if not recs:
            continue
        n = len(recs)
        k = sum(bool(r["success_by_rmse_threshold"].get(str(PRIMARY))) for r in recs)
        lo, hi = wilson_ci(k, n)
        q = [int(r["reported_queries_to_outcome_by_threshold"].get(str(PRIMARY), budget)) for r in recs]
        rm = [r["final_rmse"] for r in recs if r.get("final_rmse") is not None]
        l2 = [r["final_l2"] for r in recs if r.get("final_l2") is not None]
        rows.append({"attack": labels[attack], "n": n, "successes": k,
                     "success_rate": k / n, "ci95_low": lo, "ci95_high": hi,
                     "failures": n - k, "mean_queries_to_success_or_cap": sum(q) / n,
                     "median_rmse": median(rm) if rm else None,
                     "median_l2": median(l2) if l2 else None,
                     **{f"success_at_{t}": sum(bool(r["success_by_rmse_threshold"].get(str(t)))
                                               for r in recs) / n for t in (0.01, 0.1)}})
    return rows


def write_table(rows, stem: Path, title: str, first_col: str = "Attack"):
    if not rows:
        print(f"  (no records for {stem.name})")
        return
    with stem.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    f2 = lambda v, d: "n/a" if v is None else f"{v:.{d}f}"
    lines = [title, "", f"| {first_col} | Success at RMSE ≤ 0.05 | 95% CI | Failures | "
             "Mean queries to success or cap | Median RMSE | Median ℓ2 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['attack']} | {r['successes']}/{r['n']} ({100*r['success_rate']:.1f}%) | "
                     f"{100*r['ci95_low']:.1f}–{100*r['ci95_high']:.1f}% | {r['failures']} | "
                     f"{r['mean_queries_to_success_or_cap']:.0f} | {f2(r['median_rmse'], 4)} | "
                     f"{f2(r['median_l2'], 2)} |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("  wrote", stem.with_suffix(".md").name)


def best_rmse_at(record, grid):
    """Best confirmed RMSE after q queries (inf before the first adversarial state)."""
    curve = sorted(record.get("query_curve") or [], key=lambda p: p["base_model_evaluations"])
    xs = np.array([p["base_model_evaluations"] for p in curve], dtype=float)
    ys = np.minimum.accumulate(np.array([p["rmse"] for p in curve], dtype=float)) if curve else np.array([])
    out = np.full(len(grid), np.inf)
    if len(xs):
        idx = np.searchsorted(xs, grid, side="right") - 1
        ok = idx >= 0
        out[ok] = ys[idx[ok]]
    return out


def curves(records, attacks, budget):
    grid = np.unique(np.round(np.logspace(0, math.log10(budget), 300)).astype(int))
    data = {}
    for attack in attacks:
        recs = [r for r in records if r["attack"] == attack]
        if recs:
            m = np.vstack([best_rmse_at(r, grid) for r in recs])
            data[attack] = (np.median(m, axis=0), (m <= PRIMARY).mean(axis=0), len(recs))
    return grid, data


def plot_distortion(records, attacks, budget, path: Path, title: str):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid, data = curves(records, attacks, budget)
    if not data:
        print(f"  (no records for {path.name})"); return
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for a, (med, _, n) in data.items():
        ax.plot(grid, np.where(np.isfinite(med), med, np.nan), STYLE[a], color=COLOR[a],
                lw=2.4 if a == "tsba" else 1.6, label=LABEL[a].replace(" (ours)", ""))
    for t in (0.05, 0.02, 0.01):
        ax.axhline(t, ls=":", lw=0.8, color="0.5")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Model queries per image (log scale)")
    ax.set_ylabel(f"Median best RMSE (n = {n})")
    ax.set_title(title); ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig); print("  wrote", path.with_suffix(".png").name)


def plot_success(records, attacks, budget, path: Path, title: str):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    grid, data = curves(records, attacks, budget)
    if not data:
        print(f"  (no records for {path.name})"); return
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for a, (_, rate, n) in data.items():
        ax.plot(grid, rate, STYLE[a], color=COLOR[a], lw=2.4 if a == "tsba" else 1.6,
                label=LABEL[a].replace(" (ours)", ""))
    ax.set_xscale("log"); ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Model queries per image (log scale)")
    ax.set_ylabel(f"Success rate at RMSE ≤ {PRIMARY} (all {n} images)")
    ax.set_title(title); ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig); print("  wrote", path.with_suffix(".png").name)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "paper")
    p.add_argument("--headline-budget", type=int, default=1000)
    p.add_argument("--curve-budget", type=int, default=1000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    records = combine(a.runs)
    if not records:
        raise SystemExit(f"no records under {a.runs}")
    with (a.out / "all_records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    summary = summarize(records)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"combined {len(records)} records")

    hb = a.headline_budget
    groups = sorted({(r["dataset"], r["target"], r["seed"]) for r in records if r["budget"] == hb})
    for ds, tg, seed in groups:
        recs = select(records, dataset=ds, target=tg, seed=seed, budget=hb)
        n = len({r["image_id"] for r in recs})
        write_table(table_rows(recs, MAIN, LABEL, hb), a.out / f"table3_{ds}_{tg}_seed{seed}",
                    f"Table 3. Main comparison, {ds} {tg}, seed {seed}: {n} images, budget "
                    f"{hb:,} queries, success at RMSE ≤ {PRIMARY}; 95% CI: Wilson interval.")
        paired = [x for x in summary["paired_comparisons"] if x["dataset"] == ds
                  and x["target"] == tg and x["seed"] == seed and x["budget"] == hb]
        if paired:
            with (a.out / f"paired_{ds}_{tg}_seed{seed}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)

    abl = select(records, dataset="imagenet", target="resnet50", seed=0, budget=hb)
    if any(r["attack"] in ABL[1:] for r in abl):
        n = len({r["image_id"] for r in abl})
        write_table(table_rows(abl, ABL, ABL_LABEL, hb), a.out / "table4_ablation",
                    f"Table 4. Ablation of TSBA, ImageNet ResNet-50, {n} images, budget {hb:,}, "
                    f"success at RMSE ≤ {PRIMARY}; 95% CI: Wilson interval.", first_col="Variant")

    cb = a.curve_budget
    inet = select(records, dataset="imagenet", target="resnet50", seed=0, budget=cb)
    if not inet:
        inet, cb = abl, hb
    plot_distortion(inet, MAIN, cb, a.out / "fig3a_imagenet_query_distortion",
                    "(a) ImageNet, ResNet-50")
    plot_success(inet, MAIN, cb, a.out / "fig4_imagenet_success_vs_queries",
                 "ImageNet, ResNet-50")
    cif = select(records, dataset="cifar10", target="cifar10_resnet20", seed=0, budget=hb)
    plot_distortion(cif, MAIN, hb, a.out / "fig3b_cifar10_query_distortion",
                    "(b) CIFAR-10, ResNet-20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
