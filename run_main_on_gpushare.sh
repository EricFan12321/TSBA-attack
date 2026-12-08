#!/usr/bin/env bash
# Main TSBA experiments on a gpushare (恒源云) RTX 4090 instance.
#   bash run_main_on_gpushare.sh [--shutdown] [--skip-install] [--parallel P] [--workers W]
#                                [--device cuda|cpu] [--limit N] [--only all|imagenet|cifar10]
# Run inside tmux from the unpacked bundle folder (/hy-tmp/tsba_main).
# Jobs (200 images each, 1,000-query budget, frozen calibrated TSBA settings):
#   ImageNet ResNet-50, seeds 0,1,2 : tsba boundary_attack hsja qeba geoda surfree triangle_attack
#   ImageNet ResNet-50, seed 0      : tsba_no_projection tsba_no_tangent tsba_no_subspace tsba_dct56
#   CIFAR-10 ResNet-20, seed 0      : the seven main attacks
# Every job resumes: rerunning skips finished images. Results -> results/runs/, tables and
# figures -> results/paper/, zipped and uploaded to oss://backup/, then optional shutdown.
set -uo pipefail

SHUTDOWN=0; SKIP_INSTALL=0; PAR=4; WORKERS=16; DEVICE=cuda; LIMIT=0; ONLY=all
while [[ $# -gt 0 ]]; do
  case "$1" in
    --shutdown) SHUTDOWN=1; shift;;
    --skip-install) SKIP_INSTALL=1; shift;;
    --parallel) PAR="$2"; shift 2;;
    --workers) WORKERS="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --limit) LIMIT="$2"; shift 2;;       # test mode: first N images of each manifest
    --only) ONLY="$2"; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done

ROOT="$(cd "$(dirname "$0")" && pwd)"
[[ -d "$ROOT/code" ]] || ROOT="$(dirname "$ROOT")"
cd "$ROOT"
STAMP="$(date +%Y%m%d_%H%M)"
mkdir -p logs/jobs
LOG="$ROOT/logs/main_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
die()  { echo "FATAL: $*"; echo "Log: $LOG"; exit 1; }

export TORCH_HOME="$ROOT/torch_home" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
VENV="$ROOT/venv"; PY="$VENV/bin/python"
REVISION="bundle-$(cat code/*.py | sha256sum | cut -c1-12)"

# ------------------------------------------------------------------ 1. environment
step "1/7 Python environment"
if [[ $SKIP_INSTALL -eq 0 || ! -x "$PY" ]]; then
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    python3 -m venv "$VENV" || die "python3 -m venv failed (try: apt-get install -y python3-venv)"
  else
    echo "system Python $(python3 -V 2>&1) is too old; creating a Python 3.11 environment with conda"
    command -v conda >/dev/null 2>&1 || die "Python < 3.9 and no conda; choose an image with Python >= 3.9"
    conda create -y -q -p "$VENV" python=3.11 \
      --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main || die "conda create failed"
  fi
  "$PY" -m pip install -q -i "$MIRROR" --upgrade pip
  "$PY" -m pip install -q -i "$MIRROR" -r code/requirements-core.txt || die "pip install failed"
fi
"$PY" - "$DEVICE" <<'PY' || die "torch/CUDA check failed"
import sys, platform, torch, torchvision, numpy, scipy
print("python", platform.python_version(), "| torch", torch.__version__, "| torchvision",
      torchvision.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__)
if sys.argv[1] == "cuda":
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    print("GPU:", torch.cuda.get_device_name(0))
PY
echo "attack revision: $REVISION"

# ------------------------------------------------------------------ 2. weights
step "2/7 ResNet-50 weights"
mkdir -p "$TORCH_HOME/hub/checkpoints"
for z in "$ROOT"/../tsba_weights.zip "$ROOT"/tsba_weights.zip; do
  [[ -f "$z" ]] && "$PY" -c "import sys,zipfile,shutil,os
z=zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if n.endswith('.pth'):
        with z.open(n) as s, open(os.path.join(sys.argv[2], os.path.basename(n)),'wb') as d: shutil.copyfileobj(s,d)
" "$z" "$TORCH_HOME/hub/checkpoints" && echo "unpacked $z"
done
"$PY" - <<'PY' || die "ResNet-50 weights missing or invalid; put tsba_weights.zip in /hy-tmp"
import hashlib, os, sys, torch
from pathlib import Path
url = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
f = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / url.rsplit("/", 1)[-1]
if not f.exists():
    print("not in bundle -> downloading", url, flush=True)
    torch.hub.load_state_dict_from_url(url, model_dir=str(f.parent), check_hash=True, progress=False)
h = hashlib.sha256(f.read_bytes()).hexdigest()
print(f.name, h[:16], "OK" if h.startswith("11ad3fa6") else "HASH MISMATCH")
sys.exit(0 if h.startswith("11ad3fa6") else 1)
PY

# ------------------------------------------------------------------ 3. tests + config
step "3/7 Unit tests and frozen configuration"
(cd code && "$PY" -m unittest discover -s tests -t . 2>&1 | tail -2) || die "unit tests failed"
(cd code && "$PY" -c "
import json; from experiment_readiness import validate
c = json.load(open('experiment_config.json')); m = validate(c)
assert not m and c['status'] == 'ready', m
t = c['tsba']['per_dataset']
print('config ready | TSBA imagenet', {k: t['imagenet'][k] for k in ('step_fraction','estimation_samples','estimation_probe_fraction','dct_ratio')})
print('             | TSBA cifar10 ', {k: t['cifar10'][k] for k in ('step_fraction','estimation_samples','estimation_probe_fraction','dct_ratio')})
") || die "experiment_config.json is not frozen/ready"

# manifests (optionally truncated for a test run)
mkdir -p results/manifests_used
manifest() {  # dataset target seed -> path
  local src="dataset/$1-evaluation/selected/seed$3/$2.csv" dst="results/manifests_used/$1_$2_seed$3.csv"
  if [[ $LIMIT -gt 0 ]]; then head -n $((LIMIT + 1)) "$src" > "$dst"; else cp "$src" "$dst"; fi
  echo "$dst"
}
want() { [[ $ONLY == all || $ONLY == "$1" ]]; }

# ------------------------------------------------------------------ 4. initial adversarial examples
step "4/7 Shared initial adversarial examples"
INIT_SETS=()
want imagenet && INIT_SETS+=("imagenet resnet50 0" "imagenet resnet50 1" "imagenet resnet50 2")
want cifar10 && INIT_SETS+=("cifar10 cifar10_resnet20 0")
for s in "${INIT_SETS[@]}"; do
  read -r DS T SEED <<< "$s"
  M=$(manifest "$DS" "$T" "$SEED")
  (cd code && "$PY" generate_initializations.py --dataset "$DS" --data-root "../dataset/$DS-evaluation" \
     --target "$T" --manifest "../$M" --cache-dir "../results/init/$DS/$T/seed$SEED" \
     --model-factory prepared_targets:build_target --seed "$SEED" --device "$DEVICE" 2>&1 \
     | grep -v "Using cache" | tail -1)
  # A failure here is expected for CIFAR-10 image 1565 (counted as a failure of every attack).
done

# ------------------------------------------------------------------ 5. attack runs
step "5/7 Attack runs ($PAR jobs at a time, $WORKERS image workers each)"
MAIN="tsba boundary_attack hsja qeba geoda surfree triangle_attack"
ABL="tsba_no_projection tsba_no_tangent tsba_no_subspace tsba_dct56"
JOBS=()
if want imagenet; then
  for A in tsba $ABL; do JOBS+=("imagenet resnet50 0 $A"); done
  for SEED in 0 1 2; do for A in $MAIN; do
    [[ $SEED == 0 && $A == tsba ]] && continue; JOBS+=("imagenet resnet50 $SEED $A"); done; done
fi
want cifar10 && for A in $MAIN; do JOBS+=("cifar10 cifar10_resnet20 0 $A"); done
echo "${#JOBS[@]} jobs"

run_job() {
  local DS=$1 T=$2 SEED=$3 A=$4
  local M="results/manifests_used/${DS}_${T}_seed${SEED}.csv"
  local OUT="results/runs/$DS/$T/seed$SEED/$A.jsonl"; mkdir -p "$(dirname "$OUT")"
  (cd code && "$PY" experiment_runner.py --dataset "$DS" --data-root "../dataset/$DS-evaluation" \
     --target "$T" --attack "$A" --manifest "../$M" --initialization-cache "../results/init/$DS/$T/seed$SEED" \
     --output "../$OUT" --seed "$SEED" --budget 1000 --device "$DEVICE" \
     --model-factory prepared_targets:build_target --attack-factory attack_factory:build_attack \
     --attack-revision "$REVISION" --workers "$WORKERS") > "logs/jobs/${DS}_seed${SEED}_${A}.log" 2>&1
  local rc=$? n; n=$(grep -c . "$OUT" 2>/dev/null || echo 0)
  echo "[$(date +%H:%M:%S)] done: $DS seed$SEED $A  ($n records, exit $rc)"
}
T0=$(date +%s); i=0; PIDS=()
running() { local n=0 p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
for J in "${JOBS[@]}"; do
  while (( $(running) >= PAR )); do sleep 5; done
  i=$((i + 1)); echo "[$(date +%H:%M:%S)] start $i/${#JOBS[@]}: $J"
  run_job $J & PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done   # not a bare wait: that would also wait for the log's tee
echo "all jobs finished in $(( ($(date +%s) - T0) / 60 )) min"
grep -l -E "Traceback|Error" logs/jobs/*.log 2>/dev/null | sed 's/^/WARNING: errors in /'

# ------------------------------------------------------------------ 6. tables and figures
step "6/7 Paper tables and figures (results/paper)"
(cd code && "$PY" make_paper_outputs.py --runs ../results/runs --out ../results/paper 2>&1 | tail -5) \
  || echo "WARNING: make_paper_outputs failed; the raw runs are still packed"

# ------------------------------------------------------------------ 7. pack, upload, shutdown
step "7/7 Pack and upload to 个人数据 (oss://backup/)"
OUT="/hy-tmp/tsba_main_results_$STAMP.zip"; [[ -d /hy-tmp ]] || OUT="$ROOT/tsba_main_results_$STAMP.zip"
"$PY" - "$OUT" <<'PY' || die "packing failed"
import sys, zipfile
from pathlib import Path
roots = [Path(p) for p in ("results/runs", "results/paper", "results/manifests_used", "logs",
                           "code/experiment_config.json")]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for r in roots:
        files = [r] if r.is_file() else sorted(r.rglob("*")) if r.exists() else []
        for f in files:
            if f.is_file(): z.write(f)
    for f in sorted(Path("results/init").rglob("initialization_failures.json")):
        z.write(f)
print("packed", sys.argv[1])
PY
ls -lh "$OUT"
UPLOADED=0
if command -v oss >/dev/null 2>&1 && oss cp "$OUT" oss://backup/; then UPLOADED=1; fi
if [[ $UPLOADED -eq 1 ]]; then echo "Uploaded: oss://backup/$(basename "$OUT")"
else echo "WARNING: upload failed or oss not logged in. Results stay at $OUT"; fi
echo "Done. Log: $LOG"
if [[ $SHUTDOWN -eq 1 && $UPLOADED -eq 1 ]]; then
  echo "Shutting down in 60 s (Ctrl-C to cancel)"; sleep 60
  shutdown || echo "WARNING: shutdown failed; shut the instance down in the console."
elif [[ $SHUTDOWN -eq 1 ]]; then
  echo "Not shutting down because the upload did not succeed."
fi
