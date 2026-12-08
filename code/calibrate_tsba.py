#!/usr/bin/env python3
"""Calibrate TSBA (TSBA-E) once per dataset on the calibration split, then freeze.

Protocol (TSBA_revised.docx, Section 4.1; settings are tuned once and kept fixed for all
evaluation images, targets and seeds):
  * images: the first --n-images calibration images the calibration target classifies
    correctly, walking dataset/<dataset>-calibration/candidate_order_seed<C>.npy
    (the same selection as select_from_prepared.py; reused if already saved);
  * one shared seeded Gaussian initial adversarial example per image
    (sigma0 = 1, doubling, at most 12 attempts), its queries charged to the budget;
  * every grid setting runs on every image with the same attack seed (paired design),
    budget --budget (default 1,000) model evaluations;
  * selection rule, fixed in advance: highest success rate at RMSE <= --primary
    (default 0.05); ties broken by lower median final RMSE, then by fewer mean queries
    to reach the threshold (failures charged at the budget).

Outputs (results/calibration/<dataset>/<target>/): records.jsonl (resumable),
calibration_table.csv, calibration_table.md, chosen_settings.json.

Examples
  # ImageNet, ResNet-50 (GPU machine with the torchvision weights)
  python code/calibrate_tsba.py imagenet --target resnet50 --workers 8
  # CIFAR-10 with a model factory returning (model taking NCHW [0,1], metadata)
  python code/calibrate_tsba.py cifar10 --factory cifar10_resnet20_factory:factory \
         --target cifar10_resnet20 --workers 4
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib, itertools, json, os, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent

THRESHOLDS = (0.01, 0.05, 0.1)
_W: dict = {}  # per-worker state


# ---------------------------------------------------------------- models
def load_model(a, device):
    import torch
    if a.dataset == "imagenet":
        from select_images import build_model
        model, w = build_model(a.target, torch.device(device))
        meta = {"weights_url": w.url, "weights_enum": f"{type(w).__name__}.{w.name}"}
    else:
        mod, _, fn = a.factory.partition(":")
        model, meta = getattr(importlib.import_module(mod), fn)(device)
        model = model.to(device).eval()
    return model, meta


def make_predict(model, device):
    import torch

    def predict(image):
        x = torch.from_numpy(np.asarray(image, dtype=np.float32)[None]).to(device)
        with torch.no_grad():
            return int(model(x).argmax(1).item())
    return predict


# ---------------------------------------------------------------- data
def calibration_images(a, model, device):
    from select_from_prepared import Pool, first_correct, write_outputs
    import torch
    pool = Pool(Path(a.dataset_dir) / f"{a.dataset}-calibration")
    npz = pool.dir / "selected" / f"seed{a.calibration_seed}" / f"{a.target}.npz"
    if not npz.exists():
        chosen, examined = first_correct(model, pool, pool.order(a.calibration_seed),
                                         a.n_images, 50, torch.device(device))
        if len(chosen) < a.n_images:
            raise SystemExit(f"only {len(chosen)} correct calibration images for {a.target}")
        write_outputs(pool, a.calibration_seed, a.target, chosen,
                      dict(target=a.target, role="calibration", n_examined=examined))
    with np.load(npz) as d:
        x, y, idx = d["x"], d["y"], d["local_index"]
    if len(y) < a.n_images:
        raise SystemExit(f"{npz} holds {len(y)} images; rerun selection with --calib-n {a.n_images}")
    with (pool.dir / "index.csv").open() as f:
        ids = {int(r[0]): r[1] for r in csv.reader(f) if r[0] != "local_index"}
    return (x[:a.n_images].astype(np.float32) / 255.0, y[:a.n_images].astype(int),
            [ids[int(i)] for i in idx[:a.n_images]])


def build_initializations(a, x, y, image_ids, predict, out_dir: Path):
    from initialization import find_initial_adversarial
    path = out_dir / "initializations.npz"
    if path.exists():
        with np.load(path) as d:
            if list(d["image_ids"]) == list(image_ids):
                return d["adv"], d["evals"], d["seeds"]
    adv, evals, seeds = [], [], []
    for xi, yi, iid in zip(x, y, image_ids):
        seed = int(hashlib.sha256(f"{a.calibration_seed}\0{a.dataset}\0{a.target}\0{iid}"
                                  .encode()).hexdigest()[:8], 16)
        r = find_initial_adversarial(xi, int(yi), predict, seed=seed,
                                     initial_sigma=1.0, max_attempts=12)
        adv.append(r.adversarial); evals.append(r.base_evaluations); seeds.append(seed)
    adv, evals, seeds = np.stack(adv).astype(np.float32), np.array(evals), np.array(seeds)
    np.savez_compressed(path, adv=adv, evals=evals, seeds=seeds, image_ids=np.array(image_ids))
    return adv, evals, seeds


# ---------------------------------------------------------------- grid
def grid(a):
    keys = ("step_fraction", "estimation_samples", "estimation_probe_fraction", "dct_ratio")
    vals = (a.step_fractions, a.estimation_samples, a.probe_fractions, a.dct_ratios)
    return [dict(zip(keys, v)) for v in itertools.product(*vals)]


def config_id(c):
    return (f"eta{c['step_fraction']:g}_K{c['estimation_samples']}_"
            f"rho{c['estimation_probe_fraction']:g}_dct{c['dct_ratio']:g}")


def queries_to(curve, t):
    return next((p["base_model_evaluations"] for p in curve if p["rmse"] <= t), None)


# ---------------------------------------------------------------- workers
def worker_init(a_dict, data_path, threads):
    import torch
    torch.set_num_threads(threads)
    a = argparse.Namespace(**a_dict)
    model, _ = load_model(a, a.device)
    with np.load(data_path) as d:
        _W.update(x=d["x"], y=d["y"], adv=d["adv"], evals=d["evals"], seeds=d["seeds"],
                  ids=list(d["ids"]))
    _W["predict"] = make_predict(model, a.device)
    _W["budget"] = a.budget


def run_job(job):
    from query_oracle import CountingOracle
    from subspace import DCTSubspace
    from tsba import TSBAParams, run_tsba
    cfg, i = job
    x, y = _W["x"][i], int(_W["y"][i])
    oracle = CountingOracle(_W["predict"], budget=_W["budget"],
                            initialization_evaluations=int(_W["evals"][i]))
    c, h, w = x.shape
    sub = DCTSubspace.from_ratio(h, w, channels=c, ratio=cfg["dct_ratio"])
    params = TSBAParams(step_fraction=cfg["step_fraction"],
                        estimation_samples=cfg["estimation_samples"],
                        estimation_probe_fraction=cfg["estimation_probe_fraction"])
    t0 = time.perf_counter()
    r = run_tsba(x, _W["adv"][i], y, oracle, sub, params, seed=int(_W["seeds"][i]))
    verified = _W["predict"](r["adversarial"]) != y   # not counted
    return {"config": config_id(cfg), **cfg, "image_id": _W["ids"][i], "image_rank": i,
            "final_rmse": r["final_rmse"],
            "final_l2": float(np.linalg.norm((r["adversarial"] - x).ravel())),
            "verified_adversarial": bool(verified),
            "success": {str(t): bool(verified and r["final_rmse"] <= t) for t in THRESHOLDS},
            "queries_to": {str(t): queries_to(r["query_curve"], t) for t in THRESHOLDS},
            "total_base_evaluations": r["total_base_evaluations"],
            "initialization_base_evaluations": r["initialization_base_evaluations"],
            "iterations": r["iterations"], "stop_reason": r["stop_reason"],
            "seconds": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------- summary
def summarize(records, configs, a, out_dir: Path, meta):
    key = str(a.primary)
    rows = []
    for c in configs:
        rs = [r for r in records if r["config"] == config_id(c)]
        if not rs:
            continue
        n = len(rs)
        succ = sum(r["success"][key] for r in rs)
        q = [r["queries_to"][key] if r["success"][key] else a.budget for r in rs]
        rows.append({"config": config_id(c), **c, "n_images": n,
                     "success": succ, "success_rate": succ / n,
                     "success_at_0.01": sum(r["success"]["0.01"] for r in rs) / n,
                     "success_at_0.1": sum(r["success"]["0.1"] for r in rs) / n,
                     "median_rmse": median(r["final_rmse"] for r in rs),
                     "mean_queries_to_primary": sum(q) / n})
    rows.sort(key=lambda r: (-r["success_rate"], r["median_rmse"], r["mean_queries_to_primary"]))
    complete = [r for r in rows if r["n_images"] == a.n_images]
    with (out_dir / "calibration_table.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    lines = [f"TSBA calibration: {a.dataset}, target {a.target}, {a.n_images} calibration images, "
             f"budget {a.budget:,}; ranked by success at RMSE <= {a.primary:g}, then median RMSE", "",
             "| Rank | eta | K | rho | DCT ratio | Success | @0.01 | @0.1 | Median RMSE | Mean queries |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(rows, 1):
        lines.append(f"| {k} | {r['step_fraction']:g} | {r['estimation_samples']} | "
                     f"{r['estimation_probe_fraction']:g} | {r['dct_ratio']:g} | "
                     f"{r['success']}/{r['n_images']} | {100*r['success_at_0.01']:.0f}% | "
                     f"{100*r['success_at_0.1']:.0f}% | {r['median_rmse']:.4f} | "
                     f"{r['mean_queries_to_primary']:.0f} |")
    (out_dir / "calibration_table.md").write_text("\n".join(lines) + "\n")
    if complete and len(complete) == len(configs):
        from tsba import TSBAParams
        best = complete[0]
        params = TSBAParams(step_fraction=best["step_fraction"],
                            estimation_samples=best["estimation_samples"],
                            estimation_probe_fraction=best["estimation_probe_fraction"])
        chosen = {"dataset": a.dataset, "target": a.target, "n_images": a.n_images,
                  "budget": a.budget, "primary_rmse_threshold": a.primary,
                  "selection_rule": "max success at primary threshold; ties: lower median RMSE, "
                                    "then fewer mean queries (failures charged at budget)",
                  "chosen_config": best["config"], "dct_ratio": best["dct_ratio"],
                  "tsba_params": params.__dict__, "calibration_result": best,
                  "runner_up": complete[1] if len(complete) > 1 else None,
                  "grid_size": len(configs), "target_metadata": meta,
                  "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (out_dir / "chosen_settings.json").write_text(json.dumps(chosen, indent=2, default=str))
        return chosen
    return None


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dataset", choices=["imagenet", "cifar10"])
    p.add_argument("--target", default=None, help="imagenet: torchvision name (default resnet50)")
    p.add_argument("--factory", default=None, help="cifar10: module:function -> (model, metadata)")
    p.add_argument("--dataset-dir", default=str(ROOT / "dataset"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "calibration"))
    p.add_argument("--calibration-seed", type=int, default=100)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--primary", type=float, default=0.05)
    p.add_argument("--step-fractions", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    p.add_argument("--estimation-samples", type=int, nargs="+", default=[10, 20, 40])
    p.add_argument("--probe-fractions", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--dct-ratios", type=float, nargs="+", default=[0.25, 0.125])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--max-jobs", type=int, default=None, help="stop after this many new jobs (pilot)")
    a = p.parse_args()
    import torch
    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if a.dataset == "imagenet":
        a.target = a.target or "resnet50"
    elif not (a.factory and a.target):
        p.error("cifar10 needs --factory and --target")
    torch.set_num_threads(max(1, a.threads_per_worker))

    out_dir = Path(a.out_dir) / a.dataset / a.target
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(a, a.device)
    predict = make_predict(model, a.device)
    x, y, ids = calibration_images(a, model, a.device)
    adv, evals, seeds = build_initializations(a, x, y, ids, predict, out_dir)
    data_path = out_dir / "worker_data.npz"
    np.savez(data_path, x=x, y=y, adv=adv, evals=evals, seeds=seeds, ids=np.array(ids))
    print(f"{len(ids)} calibration images; initialization queries "
          f"median {int(np.median(evals))}, max {int(evals.max())}")

    configs = grid(a)
    rec_path = out_dir / "records.jsonl"
    records = [json.loads(l) for l in rec_path.read_text().splitlines()] if rec_path.exists() else []
    done = {(r["config"], r["image_rank"]) for r in records}
    jobs = [(c, i) for c in configs for i in range(len(ids)) if (config_id(c), i) not in done]
    if a.max_jobs is not None:
        jobs = jobs[:a.max_jobs]
    print(f"grid {len(configs)} settings x {len(ids)} images; {len(done)} done, {len(jobs)} to run")
    (out_dir / "run_settings.json").write_text(json.dumps(
        {**vars(a), "python": platform.python_version(), "torch": torch.__version__}, indent=2))

    t0 = time.time()
    with rec_path.open("a") as f:
        if a.workers <= 1:
            worker_init(vars(a), str(data_path), a.threads_per_worker)
            it = map(run_job, jobs)
        else:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            pool = ctx.Pool(a.workers, initializer=worker_init,
                            initargs=(vars(a), str(data_path), a.threads_per_worker))
            it = pool.imap_unordered(run_job, jobs, chunksize=1)
        for k, r in enumerate(it, 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            records.append(r)
            if k % 25 == 0 or k == len(jobs):
                rate = k / (time.time() - t0)
                print(f"  {k}/{len(jobs)} jobs, {rate:.2f} jobs/s, "
                      f"~{(len(jobs) - k) / rate / 60:.1f} min left", flush=True)
        if a.workers > 1:
            pool.close(); pool.join()
    chosen = summarize(records, configs, a, out_dir, meta)
    print((out_dir / "calibration_table.md").read_text().splitlines()[0])
    print("\n".join((out_dir / "calibration_table.md").read_text().splitlines()[4:9]))
    print("chosen:" if chosen else "incomplete grid; no setting chosen yet",
          chosen["chosen_config"] if chosen else "")


if __name__ == "__main__":
    main()
