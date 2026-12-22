#!/usr/bin/env bash
# Runs on Kaggle, started by kaggle/run.ipynb. Runs the steps in kaggle/steps.sh
# and always leaves a results.zip behind, even when a step fails, hangs or the
# run is cancelled. Exit code: 0 if every step passed, 1 otherwise.
#
# Overridable for testing: PAGEDLLM_OUT, PAGEDLLM_STEPS, PAGEDLLM_BUDGET_S.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${PAGEDLLM_OUT:-/kaggle/working}"
STEPS="${PAGEDLLM_STEPS:-$REPO/kaggle/steps.sh}"
BUDGET_S="${PAGEDLLM_BUDGET_S:-4200}"   # whole-run limit, protects the GPU quota
RES="$(mktemp -d)/results"
BUILD="$(dirname "$RES")/build"
mkdir -p "$OUT" "$RES/logs"
rm -f "$OUT/results.zip"
cd "$REPO"

export PATH="$PATH:/usr/local/cuda/bin:/opt/bin"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0   # single-GPU project
export PAGEDLLM_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
export PAGEDLLM_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
export PAGEDLLM_DRIVER="${PAGEDLLM_DRIVER:-none}"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'step\tstatus\texit_code\tseconds\n' > "$RES/steps.tsv"
FAILED=0
CHILD=""

record() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$RES/steps.tsv"; }

# step NAME TIMEOUT_SECONDS COMMAND...   Logs to logs/NAME.log. Never aborts the run.
step() {
  local name="$1" limit="$2"; shift 2
  local log="$RES/logs/$name.log" left=$((BUDGET_S - SECONDS)) t0=$SECONDS rc status
  if [ "$left" -le 0 ]; then
    echo "=== $name: SKIPPED (time budget used up)"; record "$name" SKIPPED - 0; FAILED=1
    return 1
  fi
  [ "$limit" -gt "$left" ] && limit="$left"
  echo "=== $name (limit ${limit}s)"
  # Background + wait lets the TERM trap fire while a step is still running.
  timeout --kill-after=10 "$limit" "$@" > "$log" 2>&1 &
  CHILD=$!
  wait "$CHILD"; rc=$?
  CHILD=""
  case "$rc" in
    0) status=PASS ;;
    124|137) status=TIMEOUT ;;
    *) status=FAIL ;;
  esac
  [ "$rc" -eq 0 ] || FAILED=1
  tail -n 40 "$log"
  echo "=== $name: $status (exit $rc, $((SECONDS - t0))s)"
  record "$name" "$status" "$rc" "$((SECONDS - t0))"
  return "$rc"
}

# skip NAME REASON   For steps whose prerequisite failed.
skip() { echo "=== $1: SKIPPED ($2)"; record "$1" SKIPPED - 0; FAILED=1; }

# Deliberately does not dump environment variables: Kaggle keeps tokens there.
hardware() {
  { date -u; cat /etc/os-release; lscpu; free -h; df -h "$OUT"; } > "$RES/hardware.txt" 2>&1
  { nvidia-smi; nvidia-smi -q; } > "$RES/nvidia-smi.txt" 2>&1
  { nvcc --version; g++ --version; cmake --version; python3 --version; } > "$RES/toolchain.txt" 2>&1
}

package() {
  trap - EXIT TERM INT
  PAGEDLLM_STARTED="$STARTED" python3 - "$RES" "$OUT/results.zip" <<'PY'
import csv, datetime, json, os, subprocess, sys, zipfile
res, out = sys.argv[1:]
def smi(field):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip().splitlines() if r.returncode == 0 else []
    except Exception:
        return []
with open(os.path.join(res, "steps.tsv")) as f:
    steps = list(csv.DictReader(f, delimiter="\t"))
manifest = {
    "commit": os.environ["PAGEDLLM_COMMIT"],
    "started_utc": os.environ["PAGEDLLM_STARTED"],
    "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "gpus": smi("name"),
    "driver": os.environ["PAGEDLLM_DRIVER"],
    "all_passed": bool(steps) and all(s["status"] == "PASS" for s in steps),
    "steps": steps,
}
with open(os.path.join(res, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
tmp = out + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(res):
        for name in sorted(files):
            p = os.path.join(root, name)
            z.write(p, os.path.relpath(p, os.path.dirname(res)))
os.replace(tmp, out)
PY
  echo; column -t -s $'\t' "$RES/steps.tsv" 2>/dev/null || cat "$RES/steps.tsv"
  if [ -f "$OUT/results.zip" ]; then
    echo "Wrote $OUT/results.zip"
  else
    echo "ERROR: could not write $OUT/results.zip"
  fi
}

interrupted() {
  echo "=== run interrupted, packaging what exists"
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  record interrupted FAIL - "$SECONDS"
  package
  exit 1
}
trap interrupted TERM INT
trap package EXIT

echo "pagedllm commit $PAGEDLLM_COMMIT"
hardware
# shellcheck source=steps.sh
source "$STEPS"
exit "$FAILED"
