#!/usr/bin/env bash
# Checks that kaggle/entry.sh always produces a usable results.zip.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# expect ZIP PYTHON_EXPRESSION   (s = step -> status, m = manifest, z = zip file)
expect() {
  python3 - "$1" "$2" <<'PY'
import json, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
assert z.testzip() is None
m = json.loads(z.read("results/manifest.json"))
s = {x["step"]: x["status"] for x in m["steps"]}
if not eval(sys.argv[2]):
    sys.exit(f"FAIL: {sys.argv[2]}\n{json.dumps(m, indent=2)}")
PY
}

# 1. Failing and hanging steps are recorded and later steps still run.
cat > "$TMP/steps1.sh" <<'S'
step good 10 echo hello
step bad 10 bash -c 'echo the real error >&2; exit 3'
step hang 1 sleep 60
step after 10 true
S
rc=0
PAGEDLLM_OUT="$TMP/o1" PAGEDLLM_STEPS="$TMP/steps1.sh" bash "$REPO/kaggle/entry.sh" >/dev/null || rc=$?
[ "$rc" = 1 ] || { echo "FAIL: expected exit 1, got $rc"; exit 1; }
expect "$TMP/o1/results.zip" \
  's == {"good": "PASS", "bad": "FAIL", "hang": "TIMEOUT", "after": "PASS"} and not m["all_passed"]'
expect "$TMP/o1/results.zip" 'b"the real error" in z.read("results/logs/bad.log")'

# 2. All steps passing gives exit 0.
echo 'step good 10 true' > "$TMP/steps2.sh"
PAGEDLLM_OUT="$TMP/o2" PAGEDLLM_STEPS="$TMP/steps2.sh" bash "$REPO/kaggle/entry.sh" >/dev/null
expect "$TMP/o2/results.zip" 'm["all_passed"] and len(m["commit"]) == 40'

# 3. The whole-run budget cuts a step short and skips the rest.
printf 'step slow 50 sleep 60\nstep never 10 true\n' > "$TMP/steps3.sh"
PAGEDLLM_BUDGET_S=2 PAGEDLLM_OUT="$TMP/o3" PAGEDLLM_STEPS="$TMP/steps3.sh" \
  bash "$REPO/kaggle/entry.sh" >/dev/null || true
expect "$TMP/o3/results.zip" 's == {"slow": "TIMEOUT", "never": "SKIPPED"}'

# 4. Cancelling the run still leaves a zip.
echo 'step slow 50 sleep 60' > "$TMP/steps4.sh"
PAGEDLLM_OUT="$TMP/o4" PAGEDLLM_STEPS="$TMP/steps4.sh" bash "$REPO/kaggle/entry.sh" >"$TMP/log4" &
pid=$!
for _ in $(seq 100); do grep -q '=== slow' "$TMP/log4" 2>/dev/null && break; sleep 0.1; done
sleep 0.3
kill -TERM "$pid"; wait "$pid" || true
expect "$TMP/o4/results.zip" 's == {"interrupted": "FAIL"}'

# 5. The notebooks are valid and their code parses.
for nb in run colab; do python3 - "$REPO/kaggle/$nb.ipynb" <<'PY'
import ast, json, sys
nb = json.load(open(sys.argv[1]))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
assert code
for c in code:
    ast.parse("".join(c["source"]))
PY
done
echo "kaggle harness: all checks passed"
