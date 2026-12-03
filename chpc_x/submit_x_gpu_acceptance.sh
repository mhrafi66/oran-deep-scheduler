#!/usr/bin/env bash
# Submit the ONE bounded X acceptance job (1 GPU). Nothing is submitted with --dry-run. Prints source/config hashes.
#   --run-dir DIR   absolute run directory (default $HOME/oran-x-acceptance/x-<UTC>); reuse it with --resume
#   --account A / --partition P   default soc-gpu-np        --mail-user U  default u1472438@umail.utah.edu
#   --conda-base D  default `conda info --base`             --conda-env E  default oran_scheduler
#   --cohorts N     default 18                               --replicates "0 1 2"
#   --resume        allow an existing run directory (every step resumes)   --dry-run
set -euo pipefail
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUN=""; ACCOUNT=soc-gpu-np; PARTITION=soc-gpu-np; MAIL=u1472438@umail.utah.edu; BASE=""; ENV=oran_scheduler
COHORTS=18; REPLICATES="0 1 2"; RESUME=0; DRY=0; EXTRA="25790023 25791032 25792041 25793050"
while (($#)); do case "$1" in
  --run-dir) RUN="$2"; shift 2;; --account) ACCOUNT="$2"; shift 2;; --partition) PARTITION="$2"; shift 2;;
  --mail-user) MAIL="$2"; shift 2;; --conda-base) BASE="$2"; shift 2;; --conda-env) ENV="$2"; shift 2;;
  --cohorts) COHORTS="$2"; shift 2;; --replicates) REPLICATES="$2"; shift 2;; --resume) RESUME=1; shift;;
  --dry-run) DRY=1; shift;; -h|--help) sed -n '2,8p' "$0"; exit 0;; *) echo "unknown option $1" >&2; exit 64;; esac; done
[ -n "$BASE" ] || BASE="$(conda info --base 2>/dev/null || true)"
[ -f "$BASE/etc/profile.d/conda.sh" ] || { echo "conda base not found; pass --conda-base" >&2; exit 2; }
RUN="${RUN:-$HOME/oran-x-acceptance/x-$(date -u +%Y%m%dT%H%M%SZ)}"; case "$RUN" in /*) ;; *) echo "--run-dir must be absolute" >&2; exit 2;; esac
if [ -e "$RUN" ] && [ $RESUME -eq 0 ]; then echo "run directory exists; pass --resume to continue it" >&2; exit 2; fi
FP="$(cat "$SRC/SOURCE_SHA256")"
echo "source=$SRC fingerprint=$FP"
( cd "$SRC" && sha256sum -c --quiet SHA256SUMS.txt ) || { echo "package manifest check failed" >&2; exit 2; }
for c in temporal/X.json temporal/X_gated_pilot.json; do echo "config $c $(sha256sum "$SRC/configs/$c" | cut -c1-64)"; done
echo "reference zip $(sha256sum "$SRC/reference/oran-phase4-integrated-2a89.zip" | cut -c1-64)"
echo "run=$RUN account=$ACCOUNT partition=$PARTITION cohorts=$COHORTS replicates=[$REPLICATES] extra_seeds=[$EXTRA]"
mkdir -p "$RUN/slurm"
CMD=(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --mail-user="$MAIL" --mail-type=BEGIN,END,FAIL
     --chdir="$SRC" --output="$RUN/slurm/%x-%j.out" --error="$RUN/slurm/%x-%j.err"
     --export=ALL,X_SOURCE="$SRC",RUN="$RUN",X_CONDA_BASE="$BASE",X_CONDA_ENV="$ENV",COHORTS="$COHORTS",REPLICATES="${REPLICATES// /:}",EXTRA_SEEDS="${EXTRA// /:}"
     "$SRC/chpc_x/x_gpu_acceptance.slurm")
if [ $DRY -eq 1 ]; then printf 'DRY RUN (not submitted):'; printf ' %q' "${CMD[@]}"; echo; exit 0; fi
"${CMD[@]}"
