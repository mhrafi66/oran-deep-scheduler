#!/usr/bin/env bash
# Read-only collector for the historical CUDA X job 16852770 state (run on the CHPC LOGIN node; no GPU, no Slurm).
# Copies only the named files from the job directory into a new small archive with SHA256s. It never writes into,
# moves, or deletes anything under the source directory and does not touch running jobs.
# usage: bash collect_x_history.sh [JOB_DIR] [OUT_TGZ]
set -euo pipefail
JOB="${1:-$HOME/oran-sx-review-20261111/corrected-X-20261112T013357Z}"
OUT="${2:-$HOME/x-history-16852770-$(date -u +%Y%m%dT%H%M%SZ).tgz}"
[ -d "$JOB" ] || { echo "MISSING job directory: $JOB" >&2; exit 2; }
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/x-history"
found=0; missing=()
copy() { # $1 = path relative to JOB (glob allowed)
  local any=0
  for f in $JOB/$1; do
    [ -e "$f" ] || continue
    any=1; found=$((found+1))
    rel="${f#$JOB/}"; mkdir -p "$STAGE/x-history/$(dirname "$rel")"
    cp -p --no-preserve=ownership "$f" "$STAGE/x-history/$rel"
  done
  [ $any -eq 1 ] || missing+=("$JOB/$1")
}
copy "candidate-X-steps.json"
copy "candidate-steps/*.pt"
copy "candidate/X/checkpoint.pt"
copy "candidate/X/results.json"
copy "candidate/X/runtime.json"
copy "frozen/*.json"
copy "*root*.json"
copy "reference/X/checkpoint.pt"
( cd "$STAGE/x-history" && find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
printf '%s\n' "job_dir=$JOB" "collected_utc=$(date -u +%FT%TZ)" "files=$found" > "$STAGE/x-history/COLLECTION.txt"
for m in "${missing[@]:-}"; do [ -n "$m" ] && echo "missing: $m" >> "$STAGE/x-history/COLLECTION.txt"; done
tar -C "$STAGE" -czf "$OUT" x-history
echo "wrote $OUT ($found files)"; sha256sum "$OUT"
cat "$STAGE/x-history/COLLECTION.txt"
[ $found -gt 0 ] || { echo "No historical X state found under $JOB; nothing usable collected." >&2; exit 3; }
